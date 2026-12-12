import sqlite3, csv, os, re
from collections import Counter, defaultdict

BASE = r"d:\hackerrank-orchestrate-december26\hackerrank-orchestrate-december26\dataset"
def q(db, sql):
    con = sqlite3.connect(os.path.join(BASE, db))
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute(sql).fetchall()]
    con.close()
    return rows

with open(os.path.join(BASE, "marketing_requests.csv"), newline="", encoding="utf-8") as f:
    mr = list(csv.DictReader(f))

al = q("ad_limits.sqlite", "SELECT * FROM ad_limits")
print("=== Distinct ad_limits reasons (not generic) ===")
generic_prefixes = (
    "Placement approval", "Current signed spend", "Current approved ceiling",
    "Approved local backup", "Earlier provisional", "Next allocation window",
    "Provisional clearance before", "Revised placement clearance",
    "Provisional allocation before", "Updated operations approval",
    "Next release for", "Signed placement clearance for the current rollout."
)
special_reasons = defaultdict(list)
for a in al:
    r = a["reason"] or ""
    if not any(r.startswith(p) for p in generic_prefixes):
        special_reasons[r].append(a["limit_id"])
print(f"Total special ad_limits reasons: {len(special_reasons)}")
for r, ids in sorted(special_reasons.items(), key=lambda x: -len(x[1]))[:40]:
    print(f"  [{len(ids)}] {ids[:3]} -> {r}")

abt = q("ab_tests.sqlite", "SELECT * FROM ab_tests")
print("\n=== Distinct ab_tests assignment_method prefixes ===")
for am, cnt in Counter((a["assignment_method"] or "")[:120] for a in abt).most_common(25):
    print(f"  [{cnt}] {am}")

print("\n=== Distinct ab_tests changed_element prefixes ===")
for ce, cnt in Counter((a["changed_element"] or "")[:120] for a in abt).most_common(25):
    print(f"  [{cnt}] {ce}")

print("\n=== net_value & max_confirmed_outcomes in mr ===")
for r in mr:
    if r["objective"] in ("net_value", "max_confirmed_outcomes"):
        # check if outcome_value_usd is empty
        if r["objective"] == "net_value" and not r["outcome_value_usd"]:
            print("  net_value empty outcome_value_usd:", r["case_id"], r["question"][:180])
