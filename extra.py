"""
VerdiGoal extra leagues from Football-Data.co.uk (free CSV files, no key, nothing to get suspended).

Runs AFTER verdigoal_engine.py (and world.py). For every league VerdiGoal does not already cover
(Scotland, Belgium, Turkey, Greece, England L1/L2, 2nd divisions, Austria, Switzerland, Nordics,
Poland, Romania, Argentina, Mexico, USA, Japan, China, Ireland...) it:
  1. downloads that league's results (this season + last season),
  2. rates every team with VerdiGoal's OWN model (the same Poisson model as the main leagues),
  3. predicts the upcoming fixtures listed in fixtures.csv / new_league_fixtures.csv,
  4. settles finished matches (WON / LOST) from the results files.
Bookmaker odds in those files are used privately (55% of the 1X2 mix, like BetMix) and are NEVER published.
Source of truth: docs/extra/<date>.json. Each run re-adds those matches to the public day files.
If anything fails, it stops quietly: the main leagues are never touched.
"""
import csv, io, os, re, time, urllib.request
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

import verdigoal_engine as E

OUT = E.OUT
XDIR = f"{OUT}/extra"
SITE = "https://www.football-data.co.uk"
UK = ZoneInfo("Europe/London")
DAYS_AHEAD = 7
KEEP_DAYS = 8

# Football-Data.co.uk divisions -> (league name, country). The main engine already covers E0, E1, SP1, I1, D1, F1, N1, P1.
DIVS = {
    "SC0": ("Premiership", "Scotland"), "SC1": ("Championship", "Scotland"),
    "SC2": ("League One", "Scotland"), "SC3": ("League Two", "Scotland"),
    "E2": ("League One", "England"), "E3": ("League Two", "England"), "EC": ("National League", "England"),
    "D2": ("2. Bundesliga", "Germany"), "I2": ("Serie B", "Italy"), "SP2": ("Segunda División", "Spain"),
    "F2": ("Ligue 2", "France"), "B1": ("Pro League", "Belgium"), "T1": ("Süper Lig", "Turkey"),
    "G1": ("Super League", "Greece"),
}
# "extra leagues" files (one file per country, all seasons). Brazil is already covered by the main engine.
NEW = {"Argentina": "ARG", "Austria": "AUT", "China": "CHN", "Denmark": "DNK", "Finland": "FIN",
       "Ireland": "IRL", "Japan": "JPN", "Mexico": "MEX", "Norway": "NOR", "Poland": "POL",
       "Romania": "ROU", "Russia": "RUS", "Sweden": "SWE", "Switzerland": "SWZ", "USA": "USA"}


SEARCH = []                                               # extra teams for the app's search
MK = {}                                                   # private market prices by match id (never saved)


def log(*a):
    print("[extra]", *a, flush=True)


def fetch_csv(path):
    req = urllib.request.Request(f"{SITE}/{path}", headers={"User-Agent": "VerdiGoal"})
    with urllib.request.urlopen(req, timeout=40) as r:
        raw = r.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    rows = list(csv.DictReader(io.StringIO(text)))
    return [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in rows]


def kickoff(date, tm):
    """Football-Data.co.uk dates are dd/mm/yyyy (old files dd/mm/yy), times are UK time."""
    for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%y %H:%M"):
        try:
            local = datetime.strptime(f"{date} {tm or '15:00'}", fmt).replace(tzinfo=UK)
            return local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            continue
    return None


def mid(key, ko, home, away):
    return f"fdu-{key.lower()}-{ko[:10].replace('-', '')}-{E.slug(home)}-{E.slug(away)}"


def num(x):
    try:
        return int(float(x))
    except Exception:
        return None


def season_codes(now_dt):
    y = now_dt.year if now_dt.month >= 7 else now_dt.year - 1
    return f"{y % 100:02d}{(y + 1) % 100:02d}", f"{(y - 1) % 100:02d}{y % 100:02d}"


def results_main(div, now_dt):
    """This season + last season for a main-format division."""
    cur_code, prev_code = season_codes(now_dt)
    out = {}
    for code in (cur_code, prev_code):
        try:
            rows = fetch_csv(f"mmz4281/{code}/{div}.csv")
        except Exception as e:
            log(f"{div} {code}: {e}")
            rows = []
        ms = []
        for r in rows:
            h, a, ko = r.get("HomeTeam"), r.get("AwayTeam"), kickoff(r.get("Date", ""), r.get("Time", ""))
            hg, ag = num(r.get("FTHG")), num(r.get("FTAG"))
            if not (h and a and ko) or hg is None or ag is None:
                continue
            ms.append({"id": mid(div, ko, h, a), "comp": f"X{div}", "kickoff": ko, "home": h, "away": a,
                       "status": "finished", "hg": hg, "ag": ag})
        out[code] = ms
        time.sleep(1)
    return out.get(cur_code, []), out.get(prev_code, [])


def results_new(code, now_dt):
    """One file with every season: split into the last 12 months (current) and the 12 before (previous)."""
    rows = fetch_csv(f"new/{code}.csv")
    cur, prev = [], []
    one, two = now_dt - timedelta(days=365), now_dt - timedelta(days=730)
    for r in rows:
        h, a, ko = r.get("Home"), r.get("Away"), kickoff(r.get("Date", ""), r.get("Time", ""))
        hg, ag = num(r.get("HG")), num(r.get("AG"))
        if not (h and a and ko) or hg is None or ag is None:
            continue
        m = {"id": mid(code, ko, h, a), "comp": f"X{code}", "kickoff": ko, "home": h, "away": a,
             "status": "finished", "hg": hg, "ag": ag, "league": r.get("League")}
        k = E.parse(ko)
        if k >= one:
            cur.append(m)
        elif k >= two:
            prev.append(m)
    time.sleep(1)
    return cur, prev


def market_from(r):
    """Fair 1X2 from the average (or Bet365) prices in a fixtures row. Kept private."""
    for h, d, a in (("AvgH", "AvgD", "AvgA"), ("B365H", "B365D", "B365A"), ("MaxH", "MaxD", "MaxA")):
        try:
            oh, od, oa = float(r[h]), float(r[d]), float(r[a])
            if min(oh, od, oa) > 1:
                inv = (1 / oh, 1 / od, 1 / oa); s = sum(inv)
                return {"home": inv[0] / s, "draw": inv[1] / s, "away": inv[2] / s}
        except Exception:
            continue
    return None


def shell(key, ko, home, away, league, country):
    return {"id": mid(key, ko, home, away), "comp": f"X{key}", "kickoff": ko, "home": home, "away": away,
            "homeName": home, "awayName": away, "homeCrest": None, "awayCrest": None,
            "status": "scheduled", "hg": None, "ag": None, "round": None, "venue": None,
            "competition": league, "country": country, "source": "Football-Data.co.uk",
            "homeSlug": E.slug(home), "awaySlug": E.slug(away), "dataStale": False,
            "extra": True, "h2h": [], "prediction": None, "result": None}


def predict_league(fixtures, cur, prev, now_dt, store):
    """Rate the league's teams with VerdiGoal's model and predict its upcoming fixtures."""
    now = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    R = E.team_ratings(cur, now, prev)
    if not R:
        return 0
    EL = E.elo_table(prev, cur, now)
    pools = cur + prev
    pos = {**E.positions_before(prev), **E.positions_before(cur)}
    formb = {**E.form_before(prev), **E.form_before(cur)}
    try:
        table = E.team_stats(cur + fixtures, R, now, pos, formb)
    except Exception:
        table = []
    byname = {t["name"]: t for t in table}
    if fixtures and table:                                # team pages in the app read this file
        f0 = fixtures[0]
        recent = sorted(cur, key=lambda m: m["kickoff"], reverse=True)[:30]
        upcoming = sorted(fixtures, key=lambda m: m["kickoff"])[:30]
        E.save(f"{OUT}/competitions/{f0['comp']}.json", {
            "code": f0["comp"], "name": f0["competition"], "country": f0["country"], "updatedAt": now,
            "source": "Football-Data.co.uk", "stale": False, "table": table,
            "results": [E._slim(m) for m in recent], "fixtures": [E._slim(m) for m in upcoming],
            "ratings": E.export_ratings(R)})
        SEARCH.extend({"n": t["name"], "s": t["slug"], "c": f0["comp"], "cn": f0["competition"]} for t in table)
    made = 0
    for m in fixtures:
        day = m["kickoff"][:10]
        dfile = store.setdefault(day, {"date": day, "matches": []})
        if any(x["id"] == m["id"] for x in dfile["matches"]):
            continue                                          # predicted earlier: keep it frozen
        pr = E.predict(R, m["home"], m["away"])
        if not pr:
            continue
        pr = E.mix_stats(pr, m["home"], m["away"], EL, pools, R["P"]["rho"])
        mk = MK.get(m["id"])
        pr, _ = E.mix_market(pr, mk, R["P"]["rho"])
        pr["market"] = bool(mk)
        h2h = E.head_to_head(m["home"], m["away"], pools, pos, formb)
        elo_line = [w for w in pr.get("why", []) if w.startswith("VerdiGoal Elo")][:1]
        try:
            base = E.reasons(m, pr, R, byname, h2h)
        except Exception:
            base = []
        parts = ["goal stats", "Elo"] + (["head-to-head"] if pr.get("mix", {}).get("h2h") else []) + \
                (["bookmaker prices"] if mk else [])
        pr["why"] = elo_line + base + [f"VerdiGoal mix: {', '.join(parts[:-1])} and {parts[-1]} combined into one prediction."]
        for side in ("home", "away"):
            t = byname.get(m[side])
            if t and "strengthRank" in t:
                pr[side + "Rank"] = t["strengthRank"]
        pr.update(moves=[], generatedAt=now, model=E.MODEL_VERSION + "-extra")
        dfile["matches"].append(dict(m, prediction=pr, h2h=h2h))
        made += 1
    return made


def settle_from(store, finished):
    """Match by teams and date (kick-off times can move a little between the two files)."""
    bypair = {}
    for f in finished:
        bypair.setdefault((f["home"], f["away"]), []).append(f)
    n = 0
    for dfile in store.values():
        for m in dfile["matches"]:
            if m.get("result") or not m.get("prediction"):
                continue
            ko = E.parse(m["kickoff"])
            f = next((x for x in bypair.get((m["home"], m["away"]), [])
                      if abs((E.parse(x["kickoff"]) - ko).total_seconds()) <= 2 * 86400), None)
            if not f:
                continue
            m.update(status="finished", hg=f["hg"], ag=f["ag"])
            rec = {"home": m["home"], "away": m["away"], "pred": m["prediction"], "result": None}
            E.settle(rec, m)
            m["result"] = rec["result"]
            n += 1
    return n


def merge_into_day_files(now_dt):
    meta = E.load(f"{OUT}/meta.json", None)
    cutoff = (now_dt - timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%d")
    added = set()
    for fn in sorted(os.listdir(XDIR)) if os.path.isdir(XDIR) else []:
        if not re.match(r"\d{4}-\d{2}-\d{2}\.json$", fn):
            continue
        day = fn[:10]
        if day < cutoff:
            os.remove(f"{XDIR}/{fn}")
            continue
        xm = E.load(f"{XDIR}/{fn}", {}).get("matches", [])
        if not xm:
            continue
        path = f"{OUT}/fixtures/{day}.json"
        dfile = E.load(path, {"date": day, "updatedAt": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"), "matches": []})
        keep = [x for x in dfile.get("matches", []) if not x.get("extra")]
        dfile["matches"] = sorted(keep + xm, key=lambda x: (x["kickoff"], x.get("competition", "")))
        E.save(path, dfile)
        added.add(day)
    if meta is not None and added:
        meta["days"] = sorted(set(meta.get("days", [])) | added)
        meta["extra"] = {"source": "Football-Data.co.uk", "days": sorted(added)}
        E.save(f"{OUT}/meta.json", meta)
    log("merged extra matches into", sorted(added))


def run():
    now_dt = datetime.now(timezone.utc)
    os.makedirs(XDIR, exist_ok=True)
    store = {}
    for fn in os.listdir(XDIR):
        if re.match(r"\d{4}-\d{2}-\d{2}\.json$", fn):
            store[fn[:10]] = E.load(f"{XDIR}/{fn}", {"date": fn[:10], "matches": []})
    try:
        horizon = now_dt + timedelta(days=DAYS_AHEAD)
        soon = now_dt + timedelta(minutes=15)
        todo = {}                                             # key -> (kind, league, country, [fixtures])
        for r in fetch_csv("fixtures.csv"):
            div = r.get("Div")
            if div not in DIVS:
                continue
            ko = kickoff(r.get("Date", ""), r.get("Time", ""))
            if not ko or not (soon < E.parse(ko) <= horizon):
                continue
            lg, ct = DIVS[div]
            sh = shell(div, ko, r["HomeTeam"], r["AwayTeam"], lg, ct)
            MK[sh["id"]] = market_from(r)
            todo.setdefault(div, ("main", lg, ct, []))[3].append(sh)
        for r in fetch_csv("new_league_fixtures.csv"):
            code = NEW.get(r.get("Country"))
            if not code:
                continue
            ko = kickoff(r.get("Date", ""), r.get("Time", ""))
            if not ko or not (soon < E.parse(ko) <= horizon):
                continue
            lg, ct = r.get("League") or "League", r["Country"]
            sh = shell(code, ko, r["Home"], r["Away"], lg, ct)
            MK[sh["id"]] = market_from(r)
            todo.setdefault(code, ("new", lg, ct, []))[3].append(sh)
        # leagues that still have matches waiting for a result
        pending = {}
        for dfile in store.values():
            for m in dfile["matches"]:
                if not m.get("result") and E.parse(m["kickoff"]) < now_dt - timedelta(hours=2):
                    key = m["comp"][1:]
                    pending[key] = "main" if key in DIVS else "new"
        made = settled = 0
        for key in sorted(set(todo) | set(pending)):
            kind = todo[key][0] if key in todo else pending[key]
            try:
                cur, prev = results_main(key, now_dt) if kind == "main" else results_new(key, now_dt)
            except Exception as e:
                log(f"{key}: results not available ({e})")
                continue
            settled += settle_from(store, cur)
            if key in todo:
                made += predict_league(todo[key][3], cur, prev, now_dt, store)
        for day, dfile in store.items():
            dfile["matches"].sort(key=lambda x: (x["kickoff"], x.get("competition", "")))
            dfile["updatedAt"] = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            E.save(f"{XDIR}/{day}.json", dfile)
        log(f"new predictions: {made}, settled: {settled}, leagues checked: {len(set(todo) | set(pending))}")
    except Exception as e:
        log("stopped early:", repr(e))
    finally:
        merge_into_day_files(now_dt)
        if SEARCH:
            idx = E.load(f"{OUT}/search.json", None)
            if idx is not None:
                have = {(t.get("s"), t.get("c")) for t in idx.get("teams", [])}
                idx["teams"] = idx.get("teams", []) + [t for t in SEARCH if (t["s"], t["c"]) not in have]
                E.save(f"{OUT}/search.json", idx)


if __name__ == "__main__":
    run()
