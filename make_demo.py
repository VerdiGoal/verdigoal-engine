"""Builds the app's bundled demo data by replaying last season day by day (offline, from openfootball)."""
import os, sys, shutil
from datetime import datetime, timedelta
out = sys.argv[1]
os.environ.update(VG_SEASON="2025", VG_OUT=out)
import verdigoal_engine as E
shutil.rmtree(out, ignore_errors=True)
E.CACHE = E.load_all()
d = datetime(2026, 2, 7)
while d <= datetime(2026, 3, 14):
    os.environ["VG_NOW"] = d.strftime("%Y-%m-%dT10:00:00Z")
    E.run()
    d += timedelta(days=1)
os.remove(os.path.join(out, "ledger.json"))
