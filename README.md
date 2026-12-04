# VerdiGoal engine (free)

Runs on GitHub for free every 4 hours. Fetches fixtures/results, predicts matches,
freezes predictions before kickoff, grades them after, and publishes JSON at:
https://YOUR-USERNAME.github.io/verdigoal-engine/fixtures/YYYY-MM-DD.json

Files produced in docs/:
- fixtures/<date>.json  matches + predictions for each day (next 7 days)
- meta.json             last update time, competitions, data source, stale flags
- track-record.json     public accuracy: sample size, hit rate, Brier score
- ledger.json           every frozen prediction and its graded result

Test on your PC:  python verdigoal_engine.py
Honest test:      python backtest.py data/*.json
