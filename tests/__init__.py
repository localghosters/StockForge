try:
    import secretshield
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "secretshield is not installed for this interpreter. Activate your virtual environment, "
        "run 'python -m pip install -r requirements-dev.txt', then 'python -m pytest' "
        "(a bare 'pytest' may belong to another Python).", name="secretshield") from exc
