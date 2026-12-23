"""Deterministic parameter-search proposals: grid, random and Gaussian-process Bayesian search."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import norm

from optimisation.space import (
    ParameterConstraint,
    SearchSpace,
    SearchSpaceError,
    canonical_config_key,
    constraint_failure,
)


def valid_grid_candidates(
    space: SearchSpace,
    constraints: Sequence[ParameterConstraint] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return constraint-satisfying grid configurations and rejected combinations."""
    valid = []
    rejected = []
    seen = set()
    for params in space.grid_configurations():
        cleaned = space.validate(params)
        key = canonical_config_key(cleaned)
        if key in seen:
            rejected.append({"params": cleaned, "reason": "duplicate configuration"})
            continue
        seen.add(key)
        failure = constraint_failure(cleaned, constraints)
        if failure is not None:
            rejected.append({"params": cleaned, "reason": failure})
            continue
        valid.append(cleaned)
    return valid, rejected


def _encode(space: SearchSpace, params: Mapping[str, Any]) -> np.ndarray:
    return np.asarray([space.spec(name).normalise(params[name]) for name in space.names], dtype=float)


class BayesianProposer:
    """Small deterministic Gaussian-process optimiser using expected improvement.

    This avoids a heavyweight dependency. The surrogate uses a fixed RBF length scale,
    unit signal variance and small observation noise. Missing dimensions are impossible
    because every specification maps to [0, 1]. Infeasible observations are not fitted;
    the next proposal is the unseen feasible candidate with the largest expected
    improvement. Invalid surrogate factorisations fall back to deterministic random order.
    """

    def __init__(
        self,
        space: SearchSpace,
        constraints: Sequence[ParameterConstraint],
        seed: int,
        budget: int,
        pool_size: int = 400,
    ):
        if not isinstance(space, SearchSpace):
            raise SearchSpaceError("space must be a SearchSpace")
        self.space = space
        self.constraints = tuple(constraints)
        self.seed = int(seed)
        self.budget = int(budget)
        self.pool_size = max(1, int(pool_size))
        self.length_scale = 0.5
        self.noise = 1e-6
        self.pool = self._build_pool()

    def _build_pool(self) -> list[dict[str, Any]]:
        if not self.space.parameters:
            return [{}]
        try:
            grid = self.space.grid_configurations()
        except SearchSpaceError:
            grid = []
        if 0 < len(grid) <= self.pool_size:
            valid, _ = valid_grid_candidates(self.space, self.constraints)
            return valid
        pool, _ = self.space.sample_configurations(self.pool_size, self.seed + 104729, self.constraints)
        return pool

    def initial_configurations(self, count: int) -> list[dict[str, Any]]:
        """Seeded random starting points, distinct from each other."""
        if not self.pool:
            return []
        rng = np.random.default_rng(self.seed)
        indices = rng.permutation(len(self.pool))[: max(0, min(int(count), len(self.pool)))]
        return [dict(self.pool[int(index)]) for index in indices]

    def next_configuration(self, trials: Sequence[Mapping[str, Any]], evaluated_keys: set[str]) -> dict[str, Any] | None:
        """Pick the next unseen pool point by expected improvement or deterministic fallback."""
        unseen = [item for item in self.pool if canonical_config_key(item) not in evaluated_keys]
        if not unseen:
            return None
        observed = [
            trial for trial in trials
            if trial.get("status") == "completed"
            and trial.get("feasible") is True
            and trial.get("score") is not None
        ]
        if not observed:
            return unseen[0]
        x = np.vstack([_encode(self.space, trial["params"]) for trial in observed])
        y = np.asarray([float(trial["score"]) for trial in observed], dtype=float)
        if not np.isfinite(y).all():
            return unseen[0]
        if x.shape[1] == 0:
            return unseen[0]
        if len(x) < 2:
            return unseen[0]
        scale = float(np.std(y))
        if scale <= 1e-12:
            return unseen[0]
        y_scaled = (y - float(np.mean(y))) / scale

        def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            sqdist = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
            return np.exp(-0.5 * sqdist / (self.length_scale ** 2))

        covariance = kernel(x, x) + self.noise * np.eye(len(x))
        try:
            factor = cho_factor(covariance, lower=True)
            alpha = cho_solve(factor, y_scaled)
        except (np.linalg.LinAlgError, ValueError):
            return unseen[0]
        candidates = np.vstack([_encode(self.space, item) for item in unseen])
        cross = kernel(x, candidates)
        mean = cross.T @ alpha
        solved = cho_solve(factor, cross)
        variance = np.diag(kernel(candidates, candidates) - cross.T @ solved)
        variance = np.clip(variance, 1e-12, None)
        std = np.sqrt(variance)
        best = float(np.max(y_scaled))
        improvement = mean - best
        z = improvement / std
        expected_improvement = improvement * norm.cdf(z) + std * norm.pdf(z)
        best_index = int(np.argmax(expected_improvement))
        return unseen[best_index]
