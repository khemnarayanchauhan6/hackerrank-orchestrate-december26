import sqlite3, os
BASE = r"d:\hackerrank-orchestrate-december26\hackerrank-orchestrate-december26\dataset"
con = sqlite3.connect(os.path.join(BASE, "ad_limits.sqlite"))
rows = con.execute("SELECT DISTINCT reason FROM ad_limits WHERE reason LIKE '%handoff%' OR reason LIKE '%Signed%' OR reason LIKE '%cleared render%' OR reason LIKE '%clearance%'").fetchall()
con.close()
print("Distinct reasons:", len(rows))
for (r,) in sorted(rows):
    if not r.startswith("Signed placement clearance for the current rollout.") and not r.startswith("Signed Northeast") and not r.startswith("Signed account finance"):
        print(" -", r)
print("\n--- Also check Signed account finance / quote / test patterns ---")
for (r,) in sorted(rows):
    if r.startswith("Signed placement clearance for the current rollout.") or r.startswith("Signed account finance"):
        print(" *", r[:180])
