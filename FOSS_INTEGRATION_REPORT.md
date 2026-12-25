# FOSS integration report

**This research was not completed.** The session ran short of tool time. No third-party library was
integrated and no dependency was added.

The table is unverified background knowledge. Licences, releases and Python compatibility were
**not checked against primary sources**; verify before adopting anything.

| Project | Licence (from memory) | Possible role | Decision |
|---|---|---|---|
| Backtrader | GPL-3.0 | backtest engine | Not integrated; copyleft and overlaps the engine |
| VectorBT | Apache-2.0 with Commons Clause | parameter sweeps | Not integrated; licence restriction |
| Zipline Reloaded | Apache-2.0 | event engine | Not evaluated |
| QSTrader | MIT | backtest engine | Not evaluated |
| bt | MIT | allocation backtests | Not evaluated |
| PyPortfolioOpt | MIT | optimiser cross-check | Candidate next step |
| Riskfolio-Lib | BSD-3-Clause | risk-based allocation | Not evaluated |
| QuantStats | Apache-2.0 | metric cross-check | Not evaluated |
| empyrical-reloaded | Apache-2.0 | metric cross-check | Candidate next step |
| alpaca-py | Apache-2.0 | data SDK | Not used |
