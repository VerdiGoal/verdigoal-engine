"""
VerdiGoal World leagues (API-Football free plan add-on).

Runs AFTER verdigoal_engine.py. Adds today's matches from leagues VerdiGoal does not cover yet
(Kenya, Africa, MLS, Saudi, Turkey, second divisions...) with VerdiGoal's OWN Poisson percentages,
built from each team's season home/away goals, recent form and previous meetings.

Free-plan rules respected:
  * only today and the 2 previous days are available (no future dates)
  * 100 requests per day -> we use at most DAILY_BUDGET, and wait between calls (per-minute limit)
If anything fails, it stops quietly: the main 12 leagues are never touched.
Source of truth: docs/world/<date>.json (kept in git). Each run re-adds those matches to the day files,
because the main engine rewrites the day files from scratch.
"""
import json, os, re, sys, time, urllib.request, urllib.error
from datetime import datetime, timezone, timedelta

import verdigoal_engine as E

KEY = os.environ.get("APIFOOTBALL_KEY", "").strip()
BASE = "https://v3.football.api-sports.io"
OUT = E.OUT
WDIR = f"{OUT}/world"
DAILY_BUDGET = 90          # of the 100 free requests (keeps a safety margin)
RUN_BUDGET = 32            # per run, so the day's budget is spread over several runs
LIST_EVERY_H = 2.5         # refresh today's match list (scores, kickoffs) at most this often
PAUSE = 6.5                # seconds between calls (free plan per-minute limit)
KEEP_DAYS = 7
AVG_H, AVG_A, K, RHO = 1.40, 1.15, 4.0, -0.08

# leagues the main engine already covers (API-Football league ids)
COVERED = {39, 40, 140, 78, 135, 61, 88, 94, 2, 71, 1, 4}
SKIP_WORDS = ("friendl", "u17", "u18", "u19", "u20", "u21", "u23", "women", "youth", "reserve", "futsal", "beach")
TOP_LEAGUES = {3: 98, 848: 96, 41: 90, 42: 86, 45: 92, 48: 85, 141: 90, 136: 90, 79: 90, 62: 88, 89: 75,
               253: 85, 307: 88, 203: 88, 179: 85, 144: 82, 197: 78, 218: 75, 207: 75, 119: 72, 103: 70,
               113: 70, 235: 75, 333: 70, 106: 70, 345: 65, 210: 65, 286: 65, 283: 68, 188: 78, 98: 72,
               292: 70, 169: 65, 128: 80, 262: 78, 13: 90, 11: 85, 12: 95, 20: 92, 6: 99, 29: 90, 36: 88}
COUNTRY = {"Kenya": 100, "World": 90, "Tanzania": 80, "Uganda": 80, "Nigeria": 80, "Ghana": 78,
           "South-Africa": 80, "Egypt": 80, "Morocco": 78, "Algeria": 72, "Tunisia": 72, "Zambia": 70,
           "Ethiopia": 68, "Rwanda": 70, "Cameroon": 66, "Ivory-Coast": 66, "Senegal": 66,
           "England": 82, "Spain": 78, "Italy": 78, "Germany": 78, "France": 76, "Portugal": 70,
           "Netherlands": 68, "Turkey": 76, "Scotland": 74, "Belgium": 72, "Greece": 66, "Saudi-Arabia": 80,
           "USA": 74, "Mexico": 70, "Argentina": 72, "Brazil": 72, "Australia": 70, "Japan": 64,
           "South-Korea": 60, "Qatar": 60, "United-Arab-Emirates": 60, "India": 60, "Indonesia": 58}

state = {"used": 0, "date": None}


def log(*a):
    print("[world]", *a, flush=True)


def call(path):
    """One API call. Returns the 'response' list, or None when the budget is used or the API refuses."""
    if state["used"] >= DAILY_BUDGET or state.get("run", 0) >= RUN_BUDGET:
        return None
    if state.get("calls"):
        time.sleep(PAUSE)
    req = urllib.request.Request(BASE + path, headers={"x-apisports-key": KEY, "User-Agent": "VerdiGoal"})
    state["used"] += 1
    state["run"] = state.get("run", 0) + 1
    state["calls"] = True
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        log("call failed", path, e)
        return None
    err = d.get("errors")
    if err:
        log("API says:", err)
        if isinstance(err, dict) and ({"requests", "rateLimit", "token", "plan"} & set(err)):
            state["run"] = RUN_BUDGET           # stop this run
        return None
    return d.get("response") or []


STATUS = {"NS": "scheduled", "TBD": "scheduled", "FT": "finished", "AET": "finished", "PEN": "finished",
          "HT": "halftime", "PST": "postponed", "CANC": "cancelled", "ABD": "cancelled", "AWD": "finished",
          "WO": "finished", "SUSP": "postponed", "INT": "live"}


def iso(s):
    return datetime.fromisoformat(s).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_match(f):
    fx, lg, tm, g = f["fixture"], f["league"], f["teams"], f["goals"]
    st = STATUS.get(fx["status"]["short"], "live")
    return {"id": f"af-{fx['id']}", "afId": fx["id"], "afLeague": lg["id"], "comp": f"AF{lg['id']}",
            "kickoff": iso(fx["date"]), "home": tm["home"]["name"], "away": tm["away"]["name"],
            "homeName": tm["home"]["name"], "awayName": tm["away"]["name"],
            "homeCrest": tm["home"].get("logo"), "awayCrest": tm["away"].get("logo"),
            "status": st, "hg": g.get("home"), "ag": g.get("away"),
            "round": None, "venue": (fx.get("venue") or {}).get("name"),
            "competition": lg["name"], "country": (lg.get("country") or "World").replace("-", " "),
            "source": "API-Football", "homeSlug": E.slug(tm["home"]["name"]), "awaySlug": E.slug(tm["away"]["name"]),
            "dataStale": False, "world": True, "h2h": [], "prediction": None, "result": None}


def wanted(f):
    lg = f["league"]
    name = (lg.get("name") or "").lower()
    if lg["id"] in COVERED or any(w in name for w in SKIP_WORDS):
        return False
    return f["fixture"]["status"]["short"] in ("NS", "TBD")


def priority(f):
    lg = f["league"]
    p = TOP_LEAGUES.get(lg["id"]) or COUNTRY.get(lg.get("country") or "", 30)
    if (lg.get("type") or "").lower() == "league":
        p += 3
    return -p


# ------------------------------------------------------------- VerdiGoal model on API-Football stats
def _n(x):
    try:
        return float(x)
    except Exception:
        return 0.0


def ppg(form):
    pts = {"W": 3, "D": 1, "L": 0}
    f = [c for c in (form or "") if c in pts]
    return (sum(pts[c] for c in f) / len(f)) if f else None


def build_prediction(m, r):
    th, ta = r["teams"]["home"], r["teams"]["away"]
    lh_, la_ = th.get("league") or {}, ta.get("league") or {}
    def venue(lg, side):
        played = _n(((lg.get("fixtures") or {}).get("played") or {}).get(side))
        gf = _n((((lg.get("goals") or {}).get("for") or {}).get("total") or {}).get(side))
        ga = _n((((lg.get("goals") or {}).get("against") or {}).get("total") or {}).get(side))
        return played, gf, ga
    nh, gfh, gah = venue(lh_, "home")
    na, gfa, gaa = venue(la_, "away")
    tot_h = _n(((lh_.get("fixtures") or {}).get("played") or {}).get("total"))
    tot_a = _n(((la_.get("fixtures") or {}).get("played") or {}).get("total"))
    if tot_h + tot_a == 0:
        return None
    hs = (gfh + AVG_H * K) / (nh + K)          # home team scoring at home (shrunk to average)
    hc = (gah + AVG_A * K) / (nh + K)          # home team conceding at home
    as_ = (gfa + AVG_A * K) / (na + K)         # away team scoring away
    ac = (gaa + AVG_H * K) / (na + K)          # away team conceding away
    lh = hs * ac / AVG_H
    la = as_ * hc / AVG_A
    fh_s, fa_s = (lh_.get("form") or ""), (la_.get("form") or "")
    def trend(fs):
        a, b = ppg(fs[-6:]), ppg(fs)
        return 0.0 if a is None or b is None else max(-1.0, min(1.0, (a - b) / 1.5))
    fh, fa = trend(fh_s), trend(fa_s)
    lh *= 1 + 0.08 * (fh - fa)
    la *= 1 + 0.08 * (fa - fh)
    lh, la = max(0.2, min(3.8, lh)), max(0.2, min(3.8, la))
    pr = E.from_lambdas(lh, la, RHO)
    few = min(nh, na) < 3
    if few and pr["confidence"] == "high":
        pr["confidence"] = "medium"
    home, away = m["home"], m["away"]
    p = pr["prob"]
    pick = pr["pick"]
    pickname = {"home": f"a {home} win", "away": f"a {away} win", "draw": "a draw"}[pick]
    why = []
    if nh:
        why.append(f"{home} at home this season: scored {int(gfh)} and conceded {int(gah)} in {int(nh)} games.")
    if na:
        why.append(f"{away} away from home: scored {int(gfa)} and conceded {int(gaa)} in {int(na)} games.")
    f5h, f5a = fh_s[-5:], fa_s[-5:]
    if f5h or f5a:
        why.append(f"Last 5: {home} {f5h or 'n/a'}, {away} {f5a or 'n/a'}.")
    h2h = []
    hw = dw = aw = 0
    for g in (r.get("h2h") or [])[:10]:
        try:
            hg, ag = g["goals"]["home"], g["goals"]["away"]
            if hg is None or ag is None:
                continue
            hn, an = g["teams"]["home"]["name"], g["teams"]["away"]["name"]
            ko = iso(g["fixture"]["date"])
            h2h.append({"id": f"af-{g['fixture']['id']}", "kickoff": ko, "date": ko[:10], "home": hn, "away": an,
                        "score": f"{hg}-{ag}", "homePos": None, "awayPos": None, "homeForm": "", "awayForm": ""})
            winner = hn if hg > ag else an if ag > hg else None
            if winner is None: dw += 1
            elif winner == home: hw += 1
            else: aw += 1
        except Exception:
            continue
    h2h.sort(key=lambda x: x["kickoff"], reverse=True)
    if hw + dw + aw:
        why.append(f"Previous meetings: {home} {hw} wins, {dw} draws, {away} {aw} wins.")
    if few:
        why.append(f"ℹ️ Early-season or cup data: only {int(min(nh, na))} games at this venue, so treat this pick with extra care.")
    why.append(f"VerdiGoal expects about {lh:.1f} goals for {home} and {la:.1f} for {away}, "
               f"which makes {pickname} the most likely result ({round(p[pick] * 100)}%).")
    pr["why"] = why[:6]
    pr["form"] = {"home": f5h, "away": f5a}
    pr["market"] = False
    pr["moves"] = []
    pr["generatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    pr["model"] = E.MODEL_VERSION + "-world"
    return pr, h2h


def settle(m):
    if m.get("result") or m["status"] != "finished" or m["hg"] is None or not m.get("prediction"):
        return
    rec = {"home": m["home"], "away": m["away"], "pred": m["prediction"], "result": None}
    E.settle(rec, {"status": "finished", "hg": m["hg"], "ag": m["ag"]})
    m["result"] = rec["result"]


# ------------------------------------------------------------- run
def merge_into_day_files(now_dt):
    """Re-add the stored world matches to the public day files and the meta day list."""
    meta = E.load(f"{OUT}/meta.json", None)
    cutoff = (now_dt - timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%d")
    added_days = set()
    for fn in sorted(os.listdir(WDIR)) if os.path.isdir(WDIR) else []:
        if not re.match(r"\d{4}-\d{2}-\d{2}\.json$", fn):
            continue
        day = fn[:10]
        if day < cutoff:
            os.remove(f"{WDIR}/{fn}")
            continue
        wm = E.load(f"{WDIR}/{fn}", {}).get("matches", [])
        if not wm:
            continue
        path = f"{OUT}/fixtures/{day}.json"
        dfile = E.load(path, {"date": day, "updatedAt": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"), "matches": []})
        main = [x for x in dfile.get("matches", []) if not x.get("world")]
        dfile["matches"] = sorted(main + wm, key=lambda x: (x["kickoff"], x.get("competition", "")))
        E.save(path, dfile)
        added_days.add(day)
    if meta is not None and added_days:
        meta["days"] = sorted(set(meta.get("days", [])) | added_days)
        meta["world"] = {"source": "API-Football", "days": sorted(added_days)}
        E.save(f"{OUT}/meta.json", meta)
    log("merged world matches into", sorted(added_days))


def run():
    now_dt = datetime.now(timezone.utc)
    today = now_dt.strftime("%Y-%m-%d")
    yday = (now_dt - timedelta(days=1)).strftime("%Y-%m-%d")
    os.makedirs(WDIR, exist_ok=True)
    st = E.load(f"{WDIR}/state.json", {})
    if st.get("date") != today:
        st = {"date": today, "used": 0, "lastList": None, "ydayDone": False}
    state["used"] = st.get("used", 0)
    if not KEY:
        log("no APIFOOTBALL_KEY secret: only re-merging stored matches")
        merge_into_day_files(now_dt)
        return
    try:
        # 1) yesterday's final scores (once a day)
        if not st.get("ydayDone"):
            ypath = f"{WDIR}/{yday}.json"
            yfile = E.load(ypath, None)
            if yfile and any(m["status"] != "finished" for m in yfile["matches"]):
                resp = call(f"/fixtures?date={yday}")
                if resp is not None:
                    byid = {f["fixture"]["id"]: f for f in resp}
                    for m in yfile["matches"]:
                        f = byid.get(m["afId"])
                        if f:
                            fresh = to_match(f)
                            m.update(status=fresh["status"], hg=fresh["hg"], ag=fresh["ag"])
                            settle(m)
                    E.save(ypath, yfile)
                    st["ydayDone"] = True
            else:
                st["ydayDone"] = True
        # 2) today's list (refresh every few hours for kickoffs, live scores and results)
        tpath = f"{WDIR}/{today}.json"
        tfile = E.load(tpath, {"date": today, "matches": []})
        last = st.get("lastList")
        fixtures = None
        if not last or (now_dt - E.parse(last)).total_seconds() > LIST_EVERY_H * 3600 or not tfile["matches"]:
            fixtures = call(f"/fixtures?date={today}")
            if fixtures is not None:
                st["lastList"] = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                E.save(f"{WDIR}/list-{today}.json", {"fixtures": fixtures})
        if fixtures is None:
            fixtures = E.load(f"{WDIR}/list-{today}.json", {}).get("fixtures", [])
        byid = {m["afId"]: m for m in tfile["matches"]}
        for f in fixtures:                               # update scores of matches we already predicted
            m = byid.get(f["fixture"]["id"])
            if m:
                fresh = to_match(f)
                m.update(status=fresh["status"], hg=fresh["hg"], ag=fresh["ag"], kickoff=fresh["kickoff"])
                settle(m)
        # 3) predict new upcoming matches, most popular leagues first
        soon = now_dt + timedelta(minutes=15)
        todo = [f for f in fixtures if wanted(f) and f["fixture"]["id"] not in byid
                and E.parse(iso(f["fixture"]["date"])) > soon]
        todo.sort(key=lambda f: (priority(f), f["fixture"]["date"]))
        made = 0
        for f in todo:
            resp = call(f"/predictions?fixture={f['fixture']['id']}")
            if resp is None:
                if state.get("run", 0) >= RUN_BUDGET or state["used"] >= DAILY_BUDGET:
                    break
                continue
            if not resp:
                continue
            m = to_match(f)
            built = build_prediction(m, resp[0])
            if not built:
                continue
            m["prediction"], m["h2h"] = built
            tfile["matches"].append(m)
            byid[m["afId"]] = m
            made += 1
        tfile["matches"].sort(key=lambda x: (x["kickoff"], x["competition"]))
        tfile["updatedAt"] = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        E.save(tpath, tfile)
        log(f"new predictions: {made}, world matches today: {len(tfile['matches'])}, requests used today: {state['used']}")
    except Exception as e:
        log("stopped early:", repr(e))
    finally:
        st["used"] = state["used"]
        E.save(f"{WDIR}/state.json", st)
        for fn in os.listdir(WDIR):                      # drop old raw lists
            if fn.startswith("list-") and fn[5:15] < yday:
                os.remove(f"{WDIR}/{fn}")
        merge_into_day_files(now_dt)


if __name__ == "__main__":
    run()
