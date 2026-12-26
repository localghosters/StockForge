"""Local storage for each user's own Alpaca keys.

The OS keyring is used when the optional `keyring` package has a working backend.
Otherwise the keys go into a plain-text file outside the project, readable only by
the owner on macOS/Linux (Windows does not enforce these permission bits).
"""

import json
import os
from pathlib import Path

SERVICE = "stockforge-alpaca"
USER = "default"


def _path() -> Path:
    base = os.environ.get("STOCKFORGE_CONFIG_DIR")
    return (Path(base) if base else Path.home() / ".config" / "stockforge") / "alpaca.json"


def _keyring():
    try:
        import keyring
        if keyring.get_keyring().priority <= 0:
            return None
        return keyring
    except Exception:
        return None


def save(key: str, secret: str) -> str:
    """Store the pair, replacing any earlier one. Returns where it was stored."""
    delete()
    payload = json.dumps({"key": key, "secret": secret})
    ring = _keyring()
    if ring:
        try:
            ring.set_password(SERVICE, USER, payload)
            return "OS keyring"
        except Exception:
            pass  # fall back to the file
    path = _path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w") as handle:
        handle.write(payload)
    path.chmod(0o600)
    return "local file"


def load():
    """Return (key, secret, source) or None. Environment variables take priority."""
    key, secret = os.environ.get("APCA_API_KEY_ID"), os.environ.get("APCA_API_SECRET_KEY")  # secretshield:ignore  (false positive: no real credential)
    if key and secret:
        return key, secret, "environment variables"
    candidates = []
    ring = _keyring()
    if ring:
        try:
            candidates.append((ring.get_password(SERVICE, USER), "OS keyring"))
        except Exception:
            pass
    try:
        candidates.append((_path().read_text(), "local file"))
    except OSError:
        pass
    for payload, source in candidates:
        try:
            data = json.loads(payload)
            if data["key"] and data["secret"]:
                return data["key"], data["secret"], source
        except (TypeError, ValueError, KeyError):
            continue
    return None


def delete() -> None:
    """Remove saved keys. Raises OSError if a stored copy could not be removed."""
    ring = _keyring()
    if ring and ring.get_password(SERVICE, USER) is not None:
        try:
            ring.delete_password(SERVICE, USER)
        except Exception as exc:
            raise OSError("could not remove the keys from the OS keyring") from exc
    _path().unlink(missing_ok=True)
