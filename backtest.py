"""Honest test: predict every 2025-26 match using ONLY games played before it."""
import json, sys, glob, os
sys.path.insert(0, os.path.dirname(__file__))
import verdigoal_engine as E

files = [a for a in sys.argv[1:] if a.endswith(".json")] or glob.glob("data/*.json")
P = dict(E.PARAMS)
for a in sys.argv[1:]:
    if "=" in a:
        k, v = a.split("="); P[k] = float(v)
def load_prev(f):
    p = os.path.join("data24", os.path.basename(f))
    if not os.path.exists(p): return []
    out = []
    for m in json.load(open(p))["matches"]:
        s = m.get("score"); s = s.get("ft") if isinstance(s, dict) else s
        if isinstance(s, list) and len(s) == 2:
            out.append({"id": "p", "kickoff": f"{m['date']}T{(m.get('time') or '15:00')[:5]}:00Z", "home": m["team1"],
                        "away": m["team2"], "status": "finished", "hg": s[0], "ag": s[1]})
    return out
tot = {"n": 0, "hit": 0, "brier": 0, "o25": 0, "btts": 0, "bands": {}}
for f in files:
    d = json.load(open(f))
    ms = []
    for i, m in enumerate(d["matches"]):
        s = m.get("score"); s = s.get("ft") if isinstance(s, dict) else s
        if not (isinstance(s, list) and len(s) == 2): continue
        ms.append({"id": i, "kickoff": f"{m['date']}T{(m.get('time') or '15:00')[:5]}:00Z", "home": m["team1"],
                   "away": m["team2"], "status": "finished", "hg": s[0], "ag": s[1]})
    ms.sort(key=lambda m: m["kickoff"])
    n0 = tot["n"]; cache = {}; prev = load_prev(f)
    for m in ms:
        day = m["kickoff"][:10]
        if day not in cache: cache = {day: E.team_ratings(ms, day + "T00:00:00Z", prev, P)}
        R = cache[day]
        if not R: continue
        p = E.predict(R, m["home"], m["away"])
        if not p: continue
        a = "home" if m["hg"] > m["ag"] else "draw" if m["hg"] == m["ag"] else "away"
        tot["n"] += 1; tot["hit"] += p["pick"] == a
        tot["brier"] += sum((p["prob"][k] - (k == a)) ** 2 for k in ("home", "draw", "away"))
        tot["o25"] += (p["prob"]["over25"] >= .5) == (m["hg"] + m["ag"] > 2)
        tot["btts"] += (p["prob"]["btts"] >= .5) == (m["hg"] > 0 and m["ag"] > 0)
        b = tot["bands"].setdefault(p["confidence"], [0, 0]); b[0] += 1; b[1] += p["pick"] == a
    print(f"{os.path.basename(f):10s} predicted {tot['n'] - n0}")
n = tot["n"]
print(f"\nMatches predicted: {n}")
print(f"1X2 pick correct:  {tot['hit']/n:.1%}   (always-pick-home baseline is usually ~43-45%)")
print(f"Brier score:       {tot['brier']/n:.3f}  (lower is better; 0.667 = pure guessing)")
print(f"Over/Under 2.5:    {tot['o25']/n:.1%}")
print(f"BTTS:              {tot['btts']/n:.1%}")
for c in ("high", "medium", "low"):
    b = tot["bands"].get(c, [0, 0])
    if b[0]: print(f"  {c:6s} confidence: {b[1]/b[0]:.1%} correct over {b[0]} matches")
