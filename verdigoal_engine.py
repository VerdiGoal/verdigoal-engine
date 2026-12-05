"""
VerdiGoal prediction engine (free, standard Python only - nothing to install).

What it does each run:
  1. Downloads this season's fixtures + results (football-data.org free key,
     or openfootball as a no-key backup).
  2. Rates every team's attack and defence from recent results.
  3. Predicts upcoming matches with a Poisson goals model.
  4. Freezes each prediction before kickoff and grades it after full time.
  5. Writes small JSON files that the VerdiGoal app reads (served free by GitHub Pages).

Run:  python verdigoal_engine.py
Key:  set environment variable FOOTBALL_DATA_KEY (kept secret in GitHub Secrets).
"""
import json, math, os, time, urllib.request, urllib.error
from datetime import datetime, timedelta, timezone

OUT = os.environ.get("VG_OUT", "docs")          # folder GitHub Pages serves
KEY = os.environ.get("FOOTBALL_DATA_KEY", "").strip()
_n = datetime.now(timezone.utc)
SEASON = os.environ.get("VG_SEASON") or str(_n.year if _n.month >= 7 else _n.year - 1)  # season start year
DAYS_AHEAD = 7
MODEL_VERSION = "verdigoal-2.0"

# football-data.org free competitions -> (name, country, openfootball file)
COMPS = {
    "PL":  ("Premier League", "England", "en.1"),
    "ELC": ("Championship", "England", "en.2"),
    "PD":  ("La Liga", "Spain", "es.1"),
    "BL1": ("Bundesliga", "Germany", "de.1"),
    "SA":  ("Serie A", "Italy", "it.1"),
    "FL1": ("Ligue 1", "France", "fr.1"),
    "DED": ("Eredivisie", "Netherlands", "nl.1"),
    "PPL": ("Primeira Liga", "Portugal", "pt.1"),
    "CL":  ("Champions League", "Europe", None),
    "BSA": ("Brasileirão", "Brazil", None),
    "WC":  ("FIFA World Cup", "World", None),
    "EC":  ("European Championship", "Europe", None),
}

# ---------------------------------------------------------------- download
def get_json(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "VerdiGoal"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")[:200]
        raise RuntimeError(f"HTTP {e.code}: {detail}") from None

STATUS_MAP = {"SCHEDULED": "scheduled", "TIMED": "scheduled", "IN_PLAY": "live",
              "PAUSED": "halftime", "FINISHED": "finished", "POSTPONED": "postponed",
              "SUSPENDED": "suspended", "CANCELLED": "cancelled", "AWARDED": "finished"}

def from_football_data(code, season):
    d = get_json(f"https://api.football-data.org/v4/competitions/{code}/matches?season={season}",
                 {"X-Auth-Token": KEY, "User-Agent": "VerdiGoal"})
    out = []
    for m in d.get("matches", []):
        ft = (m.get("score") or {}).get("fullTime") or {}
        out.append({
            "id": f"fd-{m['id']}", "comp": code,
            "kickoff": m["utcDate"],                       # UTC ISO time
            "home": m["homeTeam"].get("shortName") or m["homeTeam"]["name"],
            "away": m["awayTeam"].get("shortName") or m["awayTeam"]["name"],
            "homeCrest": m["homeTeam"].get("crest"), "awayCrest": m["awayTeam"].get("crest"),
            "status": STATUS_MAP.get(m["status"], "scheduled"),
            "hg": ft.get("home"), "ag": ft.get("away"),
            "round": m.get("matchday"),
            "venue": m.get("venue"),
        })
    return out

def from_openfootball(code, season_label):
    f = COMPS[code][2]
    if not f:
        return []
    d = get_json(f"https://raw.githubusercontent.com/openfootball/football.json/master/{season_label}/{f}.json")
    out = []
    for i, m in enumerate(d.get("matches", [])):
        s = m.get("score")
        if isinstance(s, dict):
            s = s.get("ft")
        hg, ag = (s[0], s[1]) if isinstance(s, list) and len(s) == 2 else (None, None)
        t = (m.get("time") or "15:00")[:5]
        out.append({
            "id": f"of-{f}-{season_label}-{i}", "comp": code,
            "kickoff": f"{m['date']}T{t}:00Z",            # openfootball gives local time; approximate
            "home": m["team1"], "away": m["team2"], "homeCrest": None, "awayCrest": None,
            "status": "finished" if hg is not None else "scheduled",
            "hg": hg, "ag": ag, "round": m.get("round"),
        })
    return out

def load_all():
    """Current season (for ratings, fixtures) + previous season (for head-to-head only)."""
    label = lambda y: f"{y}-{str(int(y) + 1)[-2:]}"
    prev = str(int(SEASON) - 1)
    data, prevdata, sources = {}, {}, {}
    calls = 0
    for code in COMPS:
        for season, store in ((SEASON, data), (prev, prevdata)):
            try:
                if KEY:
                    if calls:
                        time.sleep(7)                      # free tier: 10 calls/minute
                    calls += 1
                    store[code] = from_football_data(code, season)
                    sources[code] = "football-data.org"
                else:
                    store[code] = from_openfootball(code, label(season))
                    sources.setdefault(code, "openfootball")
            except Exception as e:
                print(f"[warn] {code} {season}: {e}")
                if KEY and code not in store:              # backup source so the app still gets fixtures
                    try:
                        store[code] = from_openfootball(code, label(season))
                        sources[code] = "openfootball (backup)"
                    except Exception as e2:
                        print(f"[warn] {code} {season} backup: {e2}")
    return data, prevdata, sources

# ---------------------------------------------------------------- model
# Tuned on 2025-26 and checked on 2024-25 (unseen): 51.5% 1X2, high-confidence 69%, Brier 0.590
PARAMS = {"half_life": 365, "prior": 3.0, "venue": 0.1, "form": 0.0, "rho": -0.08, "prev_weight": 1.0}
MODEL_VERSION_NOTE = "poisson-2.0"

def team_ratings(matches, now, prev=None, P=None):
    """Attack/defence strengths (overall + home/away), recency-weighted, shrunk to league average.
    Uses this season plus (down-weighted) last season so early-season numbers are stable."""
    P = P or PARAMS
    cur = [m for m in matches if m["status"] == "finished" and m["hg"] is not None and m["kickoff"] < now]
    old = [m for m in (prev or []) if m["status"] == "finished" and m["hg"] is not None and m["kickoff"] < now]
    if len(cur) < 20 and len(old) < 100:
        return None
    nowd = parse(now)
    def w(m, base=1.0): return base * 0.5 ** ((nowd - parse(m["kickoff"])).days / P["half_life"])
    pool = [(m, w(m), True) for m in cur] + [(m, w(m, P["prev_weight"]), False) for m in old]
    W = sum(k for _, k, _ in pool)
    avg_h = sum(k * m["hg"] for m, k, _ in pool) / W
    avg_a = sum(k * m["ag"] for m, k, _ in pool) / W
    T = {}
    def blank(): return {"gf": 0, "ga": 0, "xf": 0, "xa": 0, "n": 0, "hgf": 0, "hga": 0, "hxf": 0, "hxa": 0,
                         "agf": 0, "aga": 0, "axf": 0, "axa": 0, "form": [], "res": []}
    current_teams = {x for m in matches for x in (m["home"], m["away"])}
    for m, k, is_cur in pool:
        for side, gf, ga, home in ((m["home"], m["hg"], m["ag"], True), (m["away"], m["ag"], m["hg"], False)):
            if side not in current_teams:
                continue
            t = T.setdefault(side, blank())
            ef, ea = (avg_h, avg_a) if home else (avg_a, avg_h)
            t["gf"] += k * gf; t["ga"] += k * ga; t["xf"] += k * ef; t["xa"] += k * ea
            p = "h" if home else "a"
            t[p + "gf"] += k * gf; t[p + "ga"] += k * ga; t[p + "xf"] += k * ef; t[p + "xa"] += k * ea
            t["res"].append((m["kickoff"], 3 if gf > ga else 1 if gf == ga else 0, home))
            t["form"].append((m["kickoff"], "W" if gf > ga else "D" if gf == ga else "L", gf, ga, home))
            if is_cur:
                t["n"] += 1
    pr = P["prior"]
    def shrink(g, x, prior):
        return (g + prior * (avg_h + avg_a) / 2) / (x + prior * (avg_h + avg_a) / 2)
    for t in T.values():
        t["att"] = shrink(t["gf"], t["xf"], pr)
        t["def"] = shrink(t["ga"], t["xa"], pr)
        t["hatt"] = shrink(t["hgf"] + pr * t["att"] * avg_h, t["hxf"] + pr * avg_h, 0)
        t["hdef"] = shrink(t["hga"] + pr * t["def"] * avg_a, t["hxa"] + pr * avg_a, 0)
        t["aatt"] = shrink(t["agf"] + pr * t["att"] * avg_a, t["axf"] + pr * avg_a, 0)
        t["adef"] = shrink(t["aga"] + pr * t["def"] * avg_h, t["axa"] + pr * avg_h, 0)
        t["form"].sort()
        t["res"].sort()
        last = [r[1] for r in t["res"][-6:]]
        allp = [r[1] for r in t["res"]]
        t["ppg6"] = sum(last) / len(last) if last else 1.35
        t["ppg"] = sum(allp) / len(allp) if allp else 1.35
    return {"avg_h": avg_h, "avg_a": avg_a, "teams": T, "games": len(cur), "P": P}

def pois(k, l):
    return math.exp(-l) * l ** k / math.factorial(k)

def predict(R, home, away):
    th, ta = R["teams"].get(home), R["teams"].get(away)
    if not th or not ta or len(th["res"]) < 5 or len(ta["res"]) < 5:
        return None                                    # data-quality gate
    P = R["P"]
    v = P["venue"]
    att_h = (1 - v) * th["att"] + v * th["hatt"]; def_a = (1 - v) * ta["def"] + v * ta["adef"]
    att_a = (1 - v) * ta["att"] + v * ta["aatt"]; def_h = (1 - v) * th["def"] + v * th["hdef"]
    fh = max(-1.0, min(1.0, (th["ppg6"] - th["ppg"]) / 1.5))   # recent form vs season level
    fa = max(-1.0, min(1.0, (ta["ppg6"] - ta["ppg"]) / 1.5))
    lh = R["avg_h"] * att_h * def_a * (1 + P["form"] * (fh - fa))
    la = R["avg_a"] * att_a * def_h * (1 + P["form"] * (fa - fh))
    lh, la = max(lh, 0.15), max(la, 0.15)
    rho = P["rho"]
    def tau(i, j):                                     # Dixon-Coles low-score correction (more realistic draws)
        if i == 0 and j == 0: return 1 - lh * la * rho
        if i == 0 and j == 1: return 1 + lh * rho
        if i == 1 and j == 0: return 1 + la * rho
        if i == 1 and j == 1: return 1 - rho
        return 1.0
    p = {"home": 0, "draw": 0, "away": 0, "over05": 0, "over15": 0, "over25": 0, "over35": 0, "over45": 0, "btts": 0,
         "odd": 0, "hOver05": 0, "hOver15": 0, "aOver05": 0, "aOver15": 0, "hCS": 0, "aCS": 0,
         "goals01": 0, "goals23": 0, "goals4p": 0, "hWinNil": 0, "aWinNil": 0}
    scores, tot = [], 0
    for i in range(11):
        for j in range(11):
            q = pois(i, lh) * pois(j, la) * tau(i, j)
            tot += q
            scores.append((q, i, j))
            t = i + j
            p["home" if i > j else "draw" if i == j else "away"] += q
            for line, key in ((0, "over05"), (1, "over15"), (2, "over25"), (3, "over35"), (4, "over45")):
                if t > line: p[key] += q
            if i and j: p["btts"] += q
            if t % 2: p["odd"] += q
            if i > 0: p["hOver05"] += q
            if i > 1: p["hOver15"] += q
            if j > 0: p["aOver05"] += q
            if j > 1: p["aOver15"] += q
            if j == 0: p["hCS"] += q
            if i == 0: p["aCS"] += q
            if i > j and j == 0: p["hWinNil"] += q
            if j > i and i == 0: p["aWinNil"] += q
            p["goals01" if t <= 1 else "goals23" if t <= 3 else "goals4p"] += q
    for k in p:
        p[k] = round(p[k] / tot, 4)
    # Half-time result: about 45% of goals come before the break
    ht = {"htHome": 0, "htDraw": 0, "htAway": 0}
    for i in range(8):
        for j in range(8):
            q = pois(i, lh * 0.45) * pois(j, la * 0.45)
            ht["htHome" if i > j else "htDraw" if i == j else "htAway"] += q
    htot = sum(ht.values())
    for k in ht:
        p[k] = round(ht[k] / htot, 4)
    scores.sort(reverse=True)
    pick = max(("home", "draw", "away"), key=lambda k: p[k])
    top = p[pick]
    conf = "high" if top >= 0.60 else "medium" if top >= 0.45 else "low"
    fav, dog = ("home", "away") if p["home"] >= p["away"] else ("away", "home")
    return {
        "xg": [round(lh, 2), round(la, 2)], "prob": p, "pick": pick, "confidence": conf,
        "scores": [{"s": f"{i}-{j}", "p": round(q / tot, 4)} for q, i, j in scores[:5]],
        "upset": p[dog] >= 0.30 and p[fav] - p[dog] >= 0.15,
        "why": explain(th, ta, home, away, R, lh, la, p, pick),
        "form": {"home": "".join(f[1] for f in th["form"][-5:]), "away": "".join(f[1] for f in ta["form"][-5:])},
    }

def explain(th, ta, home, away, R, lh, la, p=None, pick=None):
    """Plain-language reasons built only from numbers the model actually used."""
    why = []
    def rate(x): return f"{abs(x - 1) * 100:.0f}% {'above' if x > 1 else 'below'} league average"
    if abs(th["att"] - 1) > 0.15: why.append(f"{home} attack: {rate(th['att'])}.")
    if abs(ta["att"] - 1) > 0.15: why.append(f"{away} attack: {rate(ta['att'])}.")
    if abs(th["def"] - 1) > 0.15: why.append(f"{home} concede {rate(th['def'])}.")
    if abs(ta["def"] - 1) > 0.15: why.append(f"{away} concede {rate(ta['def'])}.")
    hf = "".join(f[1] for f in th["form"][-5:]); af = "".join(f[1] for f in ta["form"][-5:])
    why.append(f"Last 5: {home} {hf or 'n/a'}, {away} {af or 'n/a'}.")
    why.append(f"League home teams score {R['avg_h']:.2f} v {R['avg_a']:.2f} away goals per game.")
    why.append(f"Expected goals: {home} {lh:.2f}, {away} {la:.2f}.")
    return why[:5]

def parse(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))

# ---------------------------------------------------------------- outputs
def load(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default

def save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))

def slug(name):
    return "".join(c if c.isalnum() else "-" for c in name.lower()).strip("-").replace("--", "-")

def res(gf, ga):
    return "W" if gf > ga else "D" if gf == ga else "L"

def team_stats(matches, R, now, pos=None, formb=None):
    """Standings, home/away splits, goal trends, form, next fixtures - all computed free from results."""
    fin = sorted([m for m in matches if m["status"] == "finished" and m["hg"] is not None], key=lambda m: m["kickoff"])
    T = {}
    def blank(n): return {"name": n, "slug": slug(n), "p": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0, "pts": 0,
                          "home": {"p": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0},
                          "away": {"p": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0},
                          "cs": 0, "fts": 0, "btts": 0, "o25": 0, "recent": [], "next": []}
    for m in matches:
        for n, cr in ((m["home"], m.get("homeCrest")), (m["away"], m.get("awayCrest"))):
            T.setdefault(n, blank(n))
            if cr: T[n]["crest"] = cr
    for m in fin:
        for side, opp, gf, ga, venue in ((m["home"], m["away"], m["hg"], m["ag"], "home"), (m["away"], m["home"], m["ag"], m["hg"], "away")):
            t, r = T[side], res(gf, ga)
            for b in (t, t[venue]):
                b["p"] += 1; b["gf"] += gf; b["ga"] += ga
                b[{"W": "w", "D": "d", "L": "l"}[r]] += 1
            t["pts"] += 3 if r == "W" else 1 if r == "D" else 0
            t["cs"] += ga == 0; t["fts"] += gf == 0; t["btts"] += gf > 0 and ga > 0; t["o25"] += gf + ga > 2
            pp = (pos or {}).get(m["id"]); fb = (formb or {}).get(m["id"], ("", ""))
            home_side = venue == "home"
            t["recent"].append({"date": m["kickoff"], "opp": opp, "v": "H" if home_side else "A",
                                "score": f"{gf}-{ga}", "r": r, "id": m["id"],
                                "pos": (pp[0] if home_side else pp[1]) if pp else None,
                                "oppPos": (pp[1] if home_side else pp[0]) if pp else None,
                                "form": fb[0] if home_side else fb[1], "oppForm": fb[1] if home_side else fb[0],
                                "homeCrest": m.get("homeCrest"), "awayCrest": m.get("awayCrest")})
    # strength rating (attack / defence) -> rank -> difficulty 1..5
    strength = {}
    if R:
        for n, t in R["teams"].items():
            strength[n] = t["att"] / max(t["def"], 0.2)
    ranked = sorted(strength, key=lambda n: -strength[n])
    def difficulty(opp):
        if opp not in strength or not ranked: return None
        pos = ranked.index(opp) / max(len(ranked) - 1, 1)     # 0 = strongest
        return 5 - min(int(pos * 5), 4)                        # 5 = hardest
    up = sorted([m for m in matches if m["status"] == "scheduled" and m["kickoff"] >= now], key=lambda m: m["kickoff"])
    for m in up:
        for side, opp, v in ((m["home"], m["away"], "H"), (m["away"], m["home"], "A")):
            if len(T[side]["next"]) < 5:
                T[side]["next"].append({"date": m["kickoff"], "opp": opp, "v": v, "id": m["id"], "diff": difficulty(opp)})
    for t in T.values():
        t["recent"] = t["recent"][-10:][::-1]
        t["form"] = "".join(x["r"] for x in t["recent"][:5][::-1])
        t["gd"] = t["gf"] - t["ga"]
        d = [x["diff"] for x in t["next"] if x["diff"]]
        t["fixtureDifficulty"] = round(sum(d) / len(d), 1) if d else None
        t["strengthRank"] = ranked.index(t["name"]) + 1 if t["name"] in ranked else None
    table = sorted(T.values(), key=lambda t: (-t["pts"], -t["gd"], -t["gf"], t["name"]))
    for i, t in enumerate(table):
        t["pos"] = i + 1
    return table

def positions_before(matches):
    """League position of both teams just BEFORE each finished match (for head-to-head context)."""
    fin = sorted([m for m in matches if m["status"] == "finished" and m["hg"] is not None], key=lambda m: m["kickoff"])
    t, out = {}, {}
    for m in fin:
        for n in (m["home"], m["away"]):
            t.setdefault(n, [0, 0, 0])                     # points, goal difference, goals for
        if sum(1 for v in t.values()) >= 4 and any(v != [0, 0, 0] for v in t.values()):
            order = sorted(t, key=lambda n: (-t[n][0], -t[n][1], -t[n][2], n))
            out[m["id"]] = (order.index(m["home"]) + 1, order.index(m["away"]) + 1)
        h, a = t[m["home"]], t[m["away"]]
        h[0] += 3 if m["hg"] > m["ag"] else 1 if m["hg"] == m["ag"] else 0
        a[0] += 3 if m["ag"] > m["hg"] else 1 if m["hg"] == m["ag"] else 0
        h[1] += m["hg"] - m["ag"]; a[1] += m["ag"] - m["hg"]; h[2] += m["hg"]; a[2] += m["ag"]
    return out

def form_before(matches):
    """Last-5 form string of both teams just BEFORE each finished match."""
    fin = sorted([m for m in matches if m["status"] == "finished" and m["hg"] is not None], key=lambda m: m["kickoff"])
    hist, out = {}, {}
    for m in fin:
        hf = "".join(hist.get(m["home"], [])[-5:]); af = "".join(hist.get(m["away"], [])[-5:])
        out[m["id"]] = (hf, af)
        hist.setdefault(m["home"], []).append(res(m["hg"], m["ag"]))
        hist.setdefault(m["away"], []).append(res(m["ag"], m["hg"]))
    return out

def reasons(m, p, R, byname, h2h):
    """Weighted, plain-language reasons. Each has a strength score; the strongest come first."""
    home, away = m["home"], m["away"]
    th, ta = R["teams"].get(home, {}), R["teams"].get(away, {})
    sh, sa = byname.get(home), byname.get(away)
    pick = p["pick"]
    fav = home if p["prob"]["home"] >= p["prob"]["away"] else away
    out = []
    def add(score, text): out.append((score, text))
    # 1. overall strength
    if th and ta:
        rh = th["att"] / max(th["def"], 0.2); ra = ta["att"] / max(ta["def"], 0.2)
        gap = abs(rh - ra) / max(min(rh, ra), 0.2)
        stronger, weaker = (home, away) if rh > ra else (away, home)
        if gap > 0.25:
            add(min(gap, 3) * 2, f"{stronger} are clearly the stronger side on attack and defence this season.")
    # 2. table
    if sh and sa and sh["p"] >= 4 and sa["p"] >= 4:
        d = abs(sh["pos"] - sa["pos"])
        if d >= 5:
            hi, lo = (sh, sa) if sh["pos"] < sa["pos"] else (sa, sh)
            add(d / 4, f"{hi['name']} are {ordinal(hi['pos'])} in the table, {lo['name']} {ordinal(lo['pos'])}: {d} places apart.")
    # 3. venue records
    if sh and sh["home"]["p"] >= 3:
        hh = sh["home"]; ppg = (3 * hh["w"] + hh["d"]) / hh["p"]
        if ppg >= 2.0: add(ppg, f"{home} are strong at home: {hh['w']}W {hh['d']}D {hh['l']}L, scoring {hh['gf'] / hh['p']:.1f} per game.")
        elif ppg <= 0.9: add(2.2 - ppg, f"{home} struggle at home: only {hh['w']} wins in {hh['p']} home games.")
    if sa and sa["away"]["p"] >= 3:
        aa = sa["away"]; ppg = (3 * aa["w"] + aa["d"]) / aa["p"]
        if ppg >= 1.8: add(ppg, f"{away} travel well: {aa['w']}W {aa['d']}D {aa['l']}L away from home.")
        elif ppg <= 0.8: add(2.2 - ppg, f"{away} have a poor away record: {aa['w']}W {aa['d']}D {aa['l']}L on the road.")
    # 4. form
    for t, s_ in ((home, sh), (away, sa)):
        if s_ and len(s_["form"]) >= 4:
            f = s_["form"]; w, l = f.count("W"), f.count("L")
            if w >= 4: add(1.8 + w * 0.2, f"{t} are in top form: {w} wins in their last {len(f)} ({f}).")
            elif l >= 4: add(1.8 + l * 0.2, f"{t} are in poor form: {l} defeats in their last {len(f)} ({f}).")
            elif f.endswith("WWW"): add(1.5, f"{t} have won their last 3 games.")
            elif f.endswith("LLL"): add(1.5, f"{t} have lost their last 3 games.")
    # 5. goals trends (supports goal markets)
    for t, s_ in ((home, sh), (away, sa)):
        if s_ and s_["p"] >= 6:
            if s_["cs"] / s_["p"] >= 0.45: add(1.2, f"{t} keep clean sheets often: {s_['cs']} in {s_['p']} games.")
            if s_["fts"] / s_["p"] >= 0.4: add(1.2, f"{t} often fail to score: blank in {s_['fts']} of {s_['p']} games.")
            if s_["o25"] / s_["p"] >= 0.7: add(1.0, f"{t}'s games are high-scoring: Over 2.5 in {s_['o25']} of {s_['p']}.")
    # 6. head-to-head
    if len(h2h) >= 3:
        w = {home: 0, away: 0, "d": 0}
        for g in h2h[:5]:
            a, b = (int(x) for x in g["score"].split("-"))
            win = g["home"] if a > b else g["away"] if b > a else "d"
            w[win if win in w else "d"] += 1
        n = min(len(h2h), 5)
        for t, o in ((home, away), (away, home)):
            if w[o] == 0 and w[t] >= 2:
                add(1.3, f"{t} are unbeaten in the last {n} meetings with {o} ({w[t]} wins).")
    # 7. the numbers
    xh, xa = p.get("xg", [0, 0]) if isinstance(p.get("xg"), list) else (0, 0)
    out.sort(key=lambda x: -x[0])
    lines = [t for _, t in out[:4]]
    lines.append(f"VerdiGoal expects about {xh:.1f} goals for {home} and {xa:.1f} for {away}, which makes {('a ' + fav + ' win') if pick != 'draw' else 'a draw'} the most likely result ({round(p['prob'][pick] * 100)}%).")
    return lines

def ordinal(n):
    return f"{n}th" if 11 <= n % 100 <= 13 else f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"

def head_to_head(home, away, pools, pos=None, formb=None):
    out = []
    pos = pos or {}
    for m in pools:
        if m["status"] == "finished" and m["hg"] is not None and {m["home"], m["away"]} == {home, away}:
            p = pos.get(m["id"])
            fb = (formb or {}).get(m["id"], ("", ""))
            out.append({"id": m["id"], "kickoff": m["kickoff"], "date": m["kickoff"][:10], "home": m["home"], "away": m["away"],
                        "score": f"{m['hg']}-{m['ag']}", "homePos": p[0] if p else None, "awayPos": p[1] if p else None,
                        "homeForm": fb[0], "awayForm": fb[1]})
    out.sort(key=lambda x: x["date"], reverse=True)
    return out[:6]

CACHE = None

def run():
    # VG_NOW lets us replay a past date (used only to build the app's demo data)
    now_dt = parse(os.environ["VG_NOW"]) if os.environ.get("VG_NOW") else datetime.now(timezone.utc)
    now = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    data, prevdata, sources = CACHE or load_all()
    if os.environ.get("VG_NOW"):
        data = {c: [dict(m, status="scheduled", hg=None, ag=None) if m["kickoff"] > now else m for m in ms]
                for c, ms in data.items()}
    ledger = load(f"{OUT}/ledger.json", {})          # frozen predictions, keyed by match id
    days, stale_flags, search = {}, {}, []
    for code, matches in data.items():
        R = team_ratings(matches, now, prevdata.get(code))
        name, country, _ = COMPS[code]
        missing = [m for m in matches if m["status"] == "scheduled"
                   and parse(m["kickoff"]) < now_dt - timedelta(days=2)]
        stale = len(missing) > 3
        if stale:
            print(f"[warn] {code}: {len(missing)} past games have no result - data is stale")
        stale_flags[code] = stale
        pools = matches + prevdata.get(code, [])
        pos = {**positions_before(prevdata.get(code, [])), **positions_before(matches)}
        formb = {**form_before(prevdata.get(code, [])), **form_before(matches)}
        table = team_stats(matches, R, now, pos, formb)
        byname = {t["name"]: t for t in table}
        for m in matches:
            ko = parse(m["kickoff"])
            if not (now_dt - timedelta(days=1) <= ko <= now_dt + timedelta(days=DAYS_AHEAD)):
                if m["id"] in ledger: settle(ledger[m["id"]], m)
                continue
            rec = ledger.get(m["id"])
            if ko > now_dt and m["status"] == "scheduled" and R and not stale:
                pr = predict(R, m["home"], m["away"])
                if pr:
                    pr["why"] = reasons(m, pr, R, byname, head_to_head(m["home"], m["away"], pools))                                   # update until kickoff; history keeps every change
                    hist = (rec or {}).get("history", [])
                    snap = {"t": now, "h": pr["prob"]["home"], "d": pr["prob"]["draw"], "a": pr["prob"]["away"]}
                    if not hist or max(abs(hist[-1][k] - snap[k]) for k in "hda") >= 0.01:
                        hist = (hist + [snap])[-20:]
                    rec = ledger[m["id"]] = {"match": m["id"], "comp": code, "home": m["home"], "away": m["away"],
                                             "kickoff": m["kickoff"], "model": MODEL_VERSION,
                                             "generatedAt": now, "pred": pr, "history": hist}
            if rec: settle(rec, m)
            day = m["kickoff"][:10]
            pred = dict(rec["pred"], moves=rec.get("history", []), generatedAt=rec.get("generatedAt"),
                        model=rec.get("model")) if rec else None
            if pred:
                for side in ("home", "away"):
                    t = byname.get(m[side])
                    if t: pred[side + "Rank"] = t["strengthRank"]
            days.setdefault(day, []).append({
                **m, "competition": name, "country": country, "source": sources.get(code),
                "homeSlug": slug(m["home"]), "awaySlug": slug(m["away"]),
                "dataStale": stale, "h2h": head_to_head(m["home"], m["away"], pools, pos, formb),
                "prediction": pred, "result": rec.get("result") if rec else None,
            })
        recent = sorted([m for m in matches if m["status"] == "finished"], key=lambda m: m["kickoff"], reverse=True)[:30]
        upcoming = sorted([m for m in matches if m["status"] == "scheduled" and m["kickoff"] >= now],
                          key=lambda m: m["kickoff"])[:30]
        save(f"{OUT}/competitions/{code}.json", {"code": code, "name": name, "country": country, "updatedAt": now,
             "source": sources.get(code), "stale": stale, "table": table,
             "results": [_slim(m) for m in recent], "fixtures": [_slim(m) for m in upcoming]})
        search += [{"n": t["name"], "s": t["slug"], "c": code, "cn": name} for t in table]
    for day, ms in days.items():
        ms.sort(key=lambda x: (x["kickoff"], x["competition"]))
        save(f"{OUT}/fixtures/{day}.json", {"date": day, "updatedAt": now, "matches": ms})
    save(f"{OUT}/ledger.json", ledger)
    save(f"{OUT}/track-record.json", track_record(ledger, now))
    save(f"{OUT}/history.json", history(ledger, now))
    save(f"{OUT}/search.json", {"updatedAt": now, "teams": search})
    save(f"{OUT}/notices.json", notices(ledger, days, now_dt))
    save(f"{OUT}/meta.json", {"updatedAt": now, "model": MODEL_VERSION, "season": SEASON,
                              "days": sorted(d for d in days if d >= (now_dt - timedelta(days=1)).strftime("%Y-%m-%d")),
                              "competitions": {c: {"name": COMPS[c][0], "country": COMPS[c][1],
                                               "source": sources.get(c), "stale": stale_flags.get(c, False)}
                                           for c in data}})
    print(f"Done: {sum(len(v) for v in days.values())} matches over {len(days)} days, ledger {len(ledger)}")

def _slim(m):
    return {"id": m["id"], "kickoff": m["kickoff"], "home": m["home"], "away": m["away"],
            "hg": m["hg"], "ag": m["ag"], "status": m["status"],
            "homeCrest": m.get("homeCrest"), "awayCrest": m.get("awayCrest")}

def review(rec):
    """Short plain-language post-match explanation, built only from the pre-match numbers and the final score."""
    p, r = rec["pred"], rec["result"]
    home, away = rec["home"], rec["away"]
    hg, ag = (int(x) for x in r["score"].split("-"))
    xh, xa = p["xg"]
    pick, actual = p["pick"], r["outcome"]
    happened = {"home": f"{home} won", "away": f"{away} won", "draw": "It ended in a draw"}
    a_pick = {"home": f"a {home} win", "away": f"an {away} win" if away[:1].lower() in "aeiou" else f"a {away} win", "draw": "a draw"}
    out = []
    if r["pickCorrect"]:
        out.append(f"Called it: {happened[actual][0].upper() + happened[actual][1:]}, as VerdiGoal predicted ({round(p['prob'][pick] * 100)}%).")
    else:
        chance = round(p["prob"][actual] * 100)
        kind = "an upset" if chance < 30 else "a surprise"
        out.append(f"{happened[actual]}, {kind}: VerdiGoal gave that result {chance}% and favoured {a_pick[pick]} ({round(p['prob'][pick] * 100)}%).")
    for team, g, x in ((home, hg, xh), (away, ag, xa)):
        if g - x >= 1.2:
            out.append(f"{team} scored {g}, well above the {x:.1f} goals expected before kickoff: clinical finishing on the day.")
        elif x - g >= 1.2:
            out.append(f"{team} scored only {g} against the {x:.1f} goals expected before kickoff: their attack misfired.")
    if not r["pickCorrect"] and pick != "draw" and actual == "draw":
        out.append("The favourite could not turn its edge into a winner, and the match ended level.")
    tot, xt = hg + ag, xh + xa
    if abs(tot - xt) >= 1.5:
        out.append(f"{tot} goal{'' if tot == 1 else 's'} in total against {xt:.1f} expected: a much {'more open' if tot > xt else 'tighter'} game than the numbers suggested.")
    return out[:4]

def settle(rec, m):
    if rec.get("result") and "review" not in rec["result"]:
        rec["result"]["review"] = review(rec)
    if rec.get("result") or m["status"] != "finished" or m["hg"] is None:
        return
    actual = "home" if m["hg"] > m["ag"] else "draw" if m["hg"] == m["ag"] else "away"
    p = rec["pred"]["prob"]
    rec["result"] = {"score": f"{m['hg']}-{m['ag']}", "outcome": actual,
                     "pickCorrect": rec["pred"]["pick"] == actual,
                     "over25Correct": (p["over25"] >= 0.5) == (m["hg"] + m["ag"] > 2),
                     "bttsCorrect": (p["btts"] >= 0.5) == (m["hg"] > 0 and m["ag"] > 0),
                     "brier": round(sum((p[k] - (k == actual)) ** 2 for k in ("home", "draw", "away")), 4)}
    rec["result"]["review"] = review(rec)

def _rate(s, key="pickCorrect"):
    return round(sum(r["result"][key] for r in s) / len(s), 4) if s else None

def track_record(ledger, now):
    s = sorted([r for r in ledger.values() if r.get("result")], key=lambda r: r["kickoff"])
    n = len(s)
    if not n:
        return {"updatedAt": now, "sample": 0}
    week = (parse(now) - timedelta(days=7)).strftime("%Y-%m-%d")
    last7 = [r for r in s if r["kickoff"] >= week]
    # calibration: of everything we said had ~X% chance, how often did it happen?
    bins = [[0, 0.0, 0] for _ in range(10)]
    for r in s:
        for k in ("home", "draw", "away"):
            p = r["pred"]["prob"][k]; b = bins[min(int(p * 10), 9)]
            b[0] += 1; b[1] += p; b[2] += r["result"]["outcome"] == k
    by_comp = {}
    for r in s:
        by_comp.setdefault(r["comp"], []).append(r)
    return {"updatedAt": now, "sample": n, "model": MODEL_VERSION,
            "from": s[0]["kickoff"][:10], "to": s[-1]["kickoff"][:10],
            "pick1x2": _rate(s), "over25": _rate(s, "over25Correct"), "btts": _rate(s, "bttsCorrect"),
            "brier": round(sum(r["result"]["brier"] for r in s) / n, 4),
            "highConfidence": _band(s, "high"), "mediumConfidence": _band(s, "medium"), "lowConfidence": _band(s, "low"),
            "last7": {"sample": len(last7), "hit": _rate(last7)},
            "byComp": {c: {"name": COMPS.get(c, (c,))[0], "sample": len(v), "hit": _rate(v)} for c, v in by_comp.items()},
            "calibration": [{"lo": i / 10, "n": b[0], "predicted": round(b[1] / b[0], 4), "actual": round(b[2] / b[0], 4)}
                            for i, b in enumerate(bins) if b[0]]}

def _band(s, c):
    b = [r for r in s if r["pred"]["confidence"] == c]
    return {"sample": len(b), "hit": _rate(b)}

def notices(ledger, days, now_dt):
    """In-app notification inbox: announcements, daily predictions ready, and won/lost results."""
    items = []
    for a in load("announcements.json", []):            # you edit this file on GitHub to post news
        if a.get("title"):
            items.append({"id": "a-" + str(a.get("id", a["title"])), "t": a.get("date", now_dt.strftime("%Y-%m-%dT08:00:00Z")),
                          "type": "news", "title": a["title"], "body": a.get("body", "")})
    today = now_dt.strftime("%Y-%m-%d")
    for day in sorted(days):
        if day < today:
            continue
        preds = [m for m in days[day] if m.get("prediction")]
        if not preds:
            continue
        top = max(preds, key=lambda m: max(m["prediction"]["prob"][k] for k in ("home", "draw", "away")))
        pk = top["prediction"]["pick"]
        name = top["home"] + " win" if pk == "home" else top["away"] + " win" if pk == "away" else "Draw"
        items.append({"id": "p-" + day, "t": day + "T05:00:00Z", "type": "predictions",
                      "title": f"{len(preds)} new predictions for {day}",
                      "body": f"Strongest pick: {name} ({top['home']} v {top['away']}). Open VerdiGoal for the full analysis.",
                      "matchId": top["id"], "kickoff": top["kickoff"]})
        break                                            # only the next day with games
    cutoff = (now_dt - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    done = sorted([r for r in ledger.values() if r.get("result") and r["kickoff"] >= cutoff and r["pred"]["confidence"] == "high"],
                  key=lambda r: r["kickoff"], reverse=True)[:20]
    for r in done:
        ok = r["result"]["pickCorrect"]
        pk = r["pred"]["pick"]
        name = r["home"] + " win" if pk == "home" else r["away"] + " win" if pk == "away" else "Draw"
        items.append({"id": "r-" + r["match"], "t": r["kickoff"], "type": "won" if ok else "lost",
                      "title": f"{'🟢 Won' if ok else '🔴 Lost'}: {name}",
                      "body": f"{r['home']} {r['result']['score']} {r['away']} · we gave it {round(r['pred']['prob'][pk] * 100)}%",
                      "matchId": r["match"], "kickoff": r["kickoff"]})
    items.sort(key=lambda x: x["t"], reverse=True)
    return {"updatedAt": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"), "items": items[:40]}

def history(ledger, now):
    s = sorted([r for r in ledger.values() if r.get("result")], key=lambda r: r["kickoff"], reverse=True)[:150]
    return {"updatedAt": now, "items": [{"id": r["match"], "comp": r["comp"], "competition": COMPS.get(r["comp"], (r["comp"],))[0],
             "home": r["home"], "away": r["away"], "kickoff": r["kickoff"], "model": r.get("model"),
             "generatedAt": r.get("generatedAt"), "pred": r["pred"], "result": r["result"]} for r in s]}

if __name__ == "__main__":
    run()
