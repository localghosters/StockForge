# Security policy

## Supported versions

Security fixes go into the latest 1.x release.

## Reporting a vulnerability

Please do **not** open a public issue with exploit details.

- Use GitHub's private reporting: the repository's **Security** tab, then **Report a vulnerability** (if it is enabled for the repository).
- If that is not available, open an issue that says you have a security concern, with no sensitive details, and ask for a private channel.

You can expect an acknowledgement within a reasonable time; this is a small open-source project, so there is no guaranteed response time.

## Scope and what StockForge does not do

- StockForge has **no broker connection and never places orders**. It reads public price data and writes local files (`database/`, `results/`).
- It needs **no credentials or API keys**. Never paste secrets, account numbers or personal financial details into issues or pull requests.
- Secret scanning (SecretShield) runs on every push and pull request, and weekly.

## Not security issues

Wrong, misleading or unprofitable *results* are not security problems; please open a normal issue (see `documentation/METHODOLOGY.md` for how results should be judged). StockForge is not financial advice.
