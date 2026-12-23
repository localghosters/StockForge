"""Search-space definitions, validation and deterministic sampling."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np


class SearchSpaceError(ValueError):
    """Raised when a parameter specification, search space or configuration is invalid."""


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in sorted(value.items())}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"value of type {type(value).__name__} is not JSON serialisable")


def canonical_config_key(params: Mapping[str, Any]) -> str:
    """Canonical JSON key used for duplicate detection and deterministic ordering."""
    if not isinstance(params, Mapping):
        raise SearchSpaceError("parameters must be a mapping")
    return json.dumps(_json_safe(dict(params)), sort_keys=True, separators=(",", ":"))


def config_hash(payload: Any) -> str:
    """Stable SHA-256 hash of a JSON-serialisable configuration or report."""
    return hashlib.sha256(
        json.dumps(_json_safe(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _unique_values(values: Sequence[Any], name: str) -> tuple[Any, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise SearchSpaceError(f"{name} must be a sequence of allowed values")
    if len(values) == 0:
        raise SearchSpaceError(f"{name} must contain at least one allowed value")
    seen = set()
    result = []
    for value in values:
        if value is None:
            key = ("none", None)
        elif isinstance(value, (bool, np.bool_)):
            key = ("bool", bool(value))
        elif isinstance(value, (int, np.integer)):
            key = ("number", int(value))
        elif isinstance(value, (float, np.floating)):
            number = float(value)
            if not math.isfinite(number):
                raise SearchSpaceError(f"{name} contains a non-finite value")
            key = ("number", number)
        elif isinstance(value, str):
            key = ("str", value)
        else:
            raise SearchSpaceError(f"{name} contains an unsupported value type: {type(value).__name__}")
        if key in seen:
            raise SearchSpaceError(f"{name} contains duplicate values")
        seen.add(key)
        result.append(value)
    return tuple(result)


@dataclass(frozen=True)
class ParameterSpec:
    """One parameter and the values or range allowed for it.

    ``kind`` is ``choice``, ``int`` or ``float``. Explicit ``values`` can be supplied for
    any kind. Integer and float specifications without explicit values use ``low``,
    ``high`` and an optional positive ``step``.
    """

    name: str
    kind: str
    values: tuple[Any, ...] = ()
    low: float | int | None = None
    high: float | int | None = None
    step: float | int | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise SearchSpaceError("parameter name must be a non-empty string")
        if self.kind not in {"choice", "int", "float"}:
            raise SearchSpaceError("parameter kind must be choice, int or float")
        if self.values:
            values = _unique_values(tuple(self.values), f"{self.name}.values")
            object.__setattr__(self, "values", values)
            if self.kind == "int" and any(
                isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in values
            ):
                raise SearchSpaceError(f"{self.name}: int parameters require integer values")
            if self.kind == "float" and any(
                isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating))
                for v in values
            ):
                raise SearchSpaceError(f"{self.name}: float parameters require numeric values")
            return
        if self.kind == "choice":
            raise SearchSpaceError(f"{self.name}: choice parameters require values")
        for label, bound in (("low", self.low), ("high", self.high)):
            if bound is None or isinstance(bound, (bool, np.bool_)):
                raise SearchSpaceError(f"{self.name}: {label} is required for {self.kind} parameters")
            if not isinstance(bound, (int, float, np.integer, np.floating)) or not math.isfinite(float(bound)):
                raise SearchSpaceError(f"{self.name}: {label} must be finite and numeric")
        if float(self.low) > float(self.high):
            raise SearchSpaceError(f"{self.name}: low cannot exceed high")
        if self.kind == "int" and (
            int(self.low) != float(self.low) or int(self.high) != float(self.high)
        ):
            raise SearchSpaceError(f"{self.name}: int parameters require integer bounds")
        if self.kind == "int":
            if self.step is None:
                object.__setattr__(self, "step", 1)
            step = self.step
            if isinstance(step, (bool, np.bool_)) or int(step) != float(step) or int(step) < 1:
                raise SearchSpaceError(f"{self.name}: int step must be a positive integer")
            object.__setattr__(self, "step", int(step))
        if self.kind == "float" and self.step is not None:
            step = float(self.step)
            if not math.isfinite(step) or step <= 0:
                raise SearchSpaceError(f"{self.name}: float step must be finite and positive")

    def grid_values(self) -> tuple[Any, ...]:
        if self.values:
            return self.values
        if self.kind == "int":
            low, high, step = int(self.low), int(self.high), int(self.step)
            values = tuple(range(low, high + 1, step))
        elif self.step is not None:
            low, high, step = float(self.low), float(self.high), float(self.step)
            count = int(math.floor((high - low) / step + 1e-9)) + 1
            values = tuple(round(low + index * step, 12) for index in range(count))
        else:
            values = (float(self.low), float(self.high))
        if not values:
            raise SearchSpaceError(f"{self.name}: range produces no allowed values")
        if len(values) > 10000:
            raise SearchSpaceError(f"{self.name}: range produces too many values")
        return tuple(values)

    def _choice_contains(self, value: Any) -> bool:
        for allowed in self.values:
            if value is None or allowed is None:
                if value is None and allowed is None:
                    return True
            elif isinstance(value, (bool, np.bool_)) or isinstance(allowed, (bool, np.bool_)):
                if isinstance(value, (bool, np.bool_)) and isinstance(allowed, (bool, np.bool_)) \
                        and bool(value) == bool(allowed):
                    return True
            elif isinstance(value, str) or isinstance(allowed, str):
                if isinstance(value, str) and isinstance(allowed, str) and value == allowed:
                    return True
            elif isinstance(value, (int, float, np.integer, np.floating)) and isinstance(
                allowed, (int, float, np.integer, np.floating)
            ):
                if float(value) == float(allowed):
                    return True
        return False

    def contains(self, value: Any) -> bool:
        if self.kind == "choice":
            return self._choice_contains(value)
        if isinstance(value, (bool, np.bool_)):
            return False
        if self.kind == "int":
            if not isinstance(value, (int, np.integer)) or int(value) != float(value):
                return False
            return int(value) in {int(item) for item in self.grid_values()}
        if self.kind == "float":
            if not isinstance(value, (int, float, np.integer, np.floating)):
                return False
            number = float(value)
            if not math.isfinite(number):
                return False
            if self.values:
                return any(math.isclose(number, float(item), rel_tol=0.0, abs_tol=1e-12)
                           for item in self.values)
            if not float(self.low) - 1e-12 <= number <= float(self.high) + 1e-12:
                return False
            if self.step is not None:
                return any(math.isclose(number, float(item), rel_tol=0.0, abs_tol=1e-9)
                           for item in self.grid_values())
            return True
        return self._choice_contains(value)

    def sample(self, rng: np.random.Generator) -> Any:
        if self.values:
            values = self.values
        elif self.kind == "int":
            values = self.grid_values()
        elif self.step is not None:
            values = self.grid_values()
        else:
            return float(rng.uniform(float(self.low), float(self.high)))
        return values[int(rng.integers(0, len(values)))]

    def normalise(self, value: Any) -> float:
        """Map an allowed value to [0, 1] for numeric surrogates."""
        if self.kind == "choice":
            values = list(self.values)
            index = values.index(value)
            return float(index / (len(values) - 1)) if len(values) > 1 else 0.0
        values = self.grid_values() if self.values else None
        if values is not None and len(values) > 1 and self.kind == "int":
            low, high = float(values[0]), float(values[-1])
        else:
            low, high = float(self.low), float(self.high)
        if high <= low:
            return 0.5
        return float((float(value) - low) / (high - low))

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "values": list(self.values) if self.values else None,
            "low": self.low,
            "high": self.high,
            "step": self.step,
        }


@dataclass(frozen=True)
class ParameterConstraint:
    """A named predicate that must return True for a parameter configuration."""

    name: str
    predicate: Callable[[Mapping[str, Any]], bool]
    description: str = ""
    definition: Mapping[str, Any] | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise SearchSpaceError("constraint name must be a non-empty string")
        if not callable(self.predicate):
            raise SearchSpaceError(f"constraint {self.name!r} predicate must be callable")
        if self.definition is not None and not isinstance(self.definition, Mapping):
            raise SearchSpaceError("constraint definition must be a mapping")

    def check(self, params: Mapping[str, Any]) -> bool:
        try:
            outcome = self.predicate(dict(params))
        except Exception as exc:  # predicate evaluation is user code; report it as invalid
            raise SearchSpaceError(f"constraint {self.name!r} failed to evaluate: {exc}") from exc
        if not isinstance(outcome, (bool, np.bool_)):
            raise SearchSpaceError(f"constraint {self.name!r} must return a boolean")
        return bool(outcome)

    def to_dict(self) -> dict:
        result = {
            "name": self.name,
            "description": self.description,
            "serializable": self.definition is not None,
        }
        if self.definition is not None:
            result["definition"] = dict(self.definition)
        return result


def less_than(left: str, right: str) -> ParameterConstraint:
    """Common constraint: parameter ``left`` must be strictly smaller than ``right``."""
    return ParameterConstraint(
        f"{left}_lt_{right}",
        lambda params: params[left] < params[right],
        f"{left} < {right}",
        definition={"type": "less_than", "left": left, "right": right},
    )


def greater_than(left: str, right: str) -> ParameterConstraint:
    """Common constraint: parameter ``left`` must be strictly greater than ``right``."""
    return ParameterConstraint(
        f"{left}_gt_{right}",
        lambda params: params[left] > params[right],
        f"{left} > {right}",
        definition={"type": "greater_than", "left": left, "right": right},
    )


def constraints_from_dicts(definitions: Sequence[Mapping[str, Any]]) -> tuple[ParameterConstraint, ...]:
    """Rebuild serialisable parameter constraints stored with an experiment."""
    constraints = []
    for entry in definitions:
        if not isinstance(entry, Mapping):
            raise SearchSpaceError("constraint entries must be mappings")
        definition = entry.get("definition")
        if not isinstance(definition, Mapping):
            raise SearchSpaceError(
                f"constraint {entry.get('name', '?')!r} has no serialisable definition"
            )
        kind = definition.get("type")
        if kind == "less_than":
            constraints.append(less_than(str(definition["left"]), str(definition["right"])))
        elif kind == "greater_than":
            constraints.append(greater_than(str(definition["left"]), str(definition["right"])))
        else:
            raise SearchSpaceError(f"unknown serialised constraint type: {kind!r}")
    return tuple(constraints)


@dataclass(frozen=True)
class SearchSpace:
    """A validated collection of parameter specifications."""

    parameters: tuple[ParameterSpec, ...] = ()

    def __post_init__(self):
        parameters = tuple(self.parameters)
        if any(not isinstance(spec, ParameterSpec) for spec in parameters):
            raise SearchSpaceError("search space entries must be ParameterSpec objects")
        names = [spec.name for spec in parameters]
        if len(set(names)) != len(names):
            raise SearchSpaceError("parameter names must be unique")
        object.__setattr__(self, "parameters", parameters)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.parameters)

    def spec(self, name: str) -> ParameterSpec:
        for spec in self.parameters:
            if spec.name == name:
                return spec
        raise SearchSpaceError(f"unknown parameter: {name}")

    def validate(self, params: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(params, Mapping):
            raise SearchSpaceError("parameters must be a mapping")
        keys = set(params)
        expected = set(self.names)
        missing = expected - keys
        extra = keys - expected
        if missing:
            raise SearchSpaceError(f"missing parameters: {', '.join(sorted(missing))}")
        if extra:
            raise SearchSpaceError(f"unknown parameters: {', '.join(sorted(extra))}")
        cleaned = {}
        for spec in self.parameters:
            value = params[spec.name]
            if not spec.contains(value):
                raise SearchSpaceError(
                    f"value {value!r} for parameter {spec.name!r} is outside the allowed domain"
                )
            if spec.kind == "int":
                value = int(value)
            elif spec.kind == "float" and not isinstance(value, (str, bool)):
                value = float(value)
            cleaned[spec.name] = value
        return cleaned

    def grid_configurations(self) -> list[dict[str, Any]]:
        """All combinations in deterministic declaration order."""
        if not self.parameters:
            return [{}]
        value_lists = [spec.grid_values() for spec in self.parameters]
        total = 1
        for values in value_lists:
            total *= len(values)
        if total > 100000:
            raise SearchSpaceError("grid search space contains more than 100000 combinations")
        return [
            {spec.name: value for spec, value in zip(self.parameters, combination)}
            for combination in itertools.product(*value_lists)
        ]

    def sample_configurations(
        self,
        count: int,
        seed: int = 42,
        constraints: Sequence[ParameterConstraint] = (),
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Seeded random sample without duplicate parameter configurations.

        Returns ``(configurations, rejected)`` where rejected records explain why a sampled
        point was discarded. The number of attempts is bounded so an impossible constraint
        set cannot loop forever.
        """
        if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 1:
            raise SearchSpaceError("sample count must be a positive integer")
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise SearchSpaceError("seed must be a nonnegative integer")
        rng = np.random.default_rng(int(seed))
        selected: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        seen: set[str] = set()
        attempts = 0
        max_attempts = max(int(count) * 20, 100)
        while len(selected) < int(count) and attempts < max_attempts:
            attempts += 1
            candidate = {spec.name: spec.sample(rng) for spec in self.parameters}
            key = canonical_config_key(candidate)
            if key in seen:
                continue
            seen.add(key)
            failure = constraint_failure(candidate, constraints)
            if failure is not None:
                rejected.append({"params": candidate, "reason": failure})
                continue
            selected.append(candidate)
        return selected, rejected

    def to_dict(self) -> dict:
        return {"parameters": [spec.to_dict() for spec in self.parameters]}


def constraint_failure(
    params: Mapping[str, Any],
    constraints: Sequence[ParameterConstraint],
) -> str | None:
    """Return the first violated constraint description, or None when all pass."""
    for constraint in constraints:
        if not isinstance(constraint, ParameterConstraint):
            raise SearchSpaceError("constraints must be ParameterConstraint objects")
        if not constraint.check(params):
            return f"constraint failed: {constraint.name} ({constraint.description})".strip()
    return None


def search_space_from_dict(data: Mapping[str, Any]) -> SearchSpace:
    """Build a SearchSpace from a JSON-style mapping (``param: values`` or ranges)."""
    if not isinstance(data, Mapping):
        raise SearchSpaceError("search space must be a mapping of parameter names to definitions")
    specs = []
    for name, definition in data.items():
        if isinstance(definition, Mapping):
            kind = definition.get("kind")
            values = definition.get("values")
            if kind is None:
                if values is not None:
                    kind = "choice"
                elif "low" in definition and "high" in definition:
                    kind = "int" if all(
                        isinstance(definition[key], (int, np.integer))
                        and not isinstance(definition[key], (bool, np.bool_))
                        for key in ("low", "high")
                    ) else "float"
                else:
                    raise SearchSpaceError(f"{name}: cannot infer parameter kind")
            specs.append(ParameterSpec(
                name=str(name),
                kind=str(kind),
                values=tuple(values) if values is not None else (),
                low=definition.get("low"),
                high=definition.get("high"),
                step=definition.get("step"),
            ))
        elif isinstance(definition, (list, tuple)):
            specs.append(ParameterSpec(name=str(name), kind="choice", values=tuple(definition)))
        else:
            raise SearchSpaceError(f"{name}: definition must be a list of values or a mapping")
    return SearchSpace(tuple(specs))
