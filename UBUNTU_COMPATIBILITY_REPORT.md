# Ubuntu compatibility

Build environment: Ubuntu 24.04. The reporter's Python is 3.14.4; 3.14.6 was tested.

## Setup
    python3 -m venv .venv && source .venv/bin/activate
    python -m pip install -r requirements-dev.txt
    python -m pytest
    python stockforge.py doctor

## Findings
- `No module named 'secretshield'`: environment problem (a bare `pytest` from another Python).
  SecretShield is a required external dependency, listed in `requirements.txt`, which
  `requirements-dev.txt` includes. `tests/__init__.py` now explains this in the error.
- `use_container_width`: all uses replaced with `width=` (streamlit>=1.55 is already required).
- `doctor` now also checks scipy and secretshield. It passed (without `--online`).
- SecretShield masks ordinary file paths in doctor output and tracebacks as `********` (false
  positive in SecretShield, not changed here).
