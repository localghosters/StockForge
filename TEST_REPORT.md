# Test report

- All 50 test files, run one at a time (single CPU): **536 passed, 0 failed, 0 skipped, 0 timed out**,
  with the optional libraries installed. Afterwards only a comment was added to one source line.
- "Library missing" behaviour is tested by blocking the import.
- Clean virtualenv: `pip install -r requirements-optional.txt pytest` succeeded; 26 focused tests passed.
- `compileall`: passed. `secretshield scan .` (0.13.2): no findings.
- ruff (E,F,W, 120 columns) on new and changed files before the last edit: 4 findings; one unused import
  removed, two long ignore-comment lines and the intentional `import secretshield` left. No project linter is configured.
- Dashboard: Streamlit AppTest only; **no browser test**.
- Alpaca: mocks only. Keyring: not exercised against a real backend.

## SecretShield 0.13.2 observations
- Runtime redaction still **misses an Alpaca-style key ID**. `.secretshield-rules.toml` adds a scan
  rule; in a runtime `redact()` check the rule had no effect.
- It replaced the file names in Python tracebacks with `********` during development (false positive
  that makes debugging harder).
- Supported ignore syntax: `# secretshield:ignore` on the line where the finding starts.

## Reliability follow-up (supersedes the counts above)
| Python | Test files | Passed | Failed | Skipped | Timeouts |
|---|---|---|---|---|---|
| 3.12.3 | 51 | 543 | 0 | 0 | 0 |
| 3.13.14 | 51 | 543 | 0 | 0 | 0 |
| 3.14.6 | 51 | 543 | 0 | 0 | 0 |

Files were run one at a time (not as one `pytest` collection). `compileall` passed; `secretshield scan .`
found nothing; `python stockforge.py doctor` passed on 3.12 without `--online`. Lint was not rerun after
this round's edits. Dashboard checks are Streamlit AppTest only, not a browser.

## SecretShield 0.13.2 custom rules
`.secretshield-rules.toml` affects `secretshield scan` only. Runtime `redact()`, output protection and
`secretshield run` use built-in detectors and entropy only. A patch for SecretShield is provided
separately; StockForge does not depend on it.
