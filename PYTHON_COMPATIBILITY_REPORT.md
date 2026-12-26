# Python compatibility

| Python | numpy | pandas | scipy | streamlit | yfinance | pytest | Test result |
|---|---|---|---|---|---|---|---|
| 3.12.3 | 2.5.4 | 3.0.6 | 1.18.1 | 1.69.0 | 1.9.0 | 9.2.0 | 543 passed |
| 3.13.14 | 2.5.5 | 3.1.2 | 1.18.1 | 1.69.0 | 1.9.0 | 9.2.0 | 543 passed |
| 3.14.6 | 2.5.5 | 3.1.2 | 1.18.1 | 1.69.0 | 1.9.0 | 9.2.0 | 543 passed |

Optional libraries (empyrical-reloaded, PyPortfolioOpt with cvxpy 1.10.0, keyring) installed on all
three. Tested on Linux only. CI now lists 3.12, 3.13 and 3.14 explicitly (not yet run on GitHub).
Versions are unpinned, so later releases may behave differently. There is no `pyproject.toml`, so no
classifiers were added.
