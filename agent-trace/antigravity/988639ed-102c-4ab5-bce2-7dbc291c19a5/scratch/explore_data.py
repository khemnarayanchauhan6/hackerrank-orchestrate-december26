import sqlite3, csv, os, json
from collections import Counter, defaultdict

BASE = r"d:\hackerrank-orchestrate-december26\hackerrank-orchestrate-december26\dataset"

def q(db, sql):
    con = sqlite3.connect(os.path.join(BASE, db))
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute(sql).fetchall()]
    con.close()
    return rows

with open(os.path.join(BASE, "marketing_requests.csv"), newline="", encoding="utf-8") as f:
    mr = {r["case_id"]: r for r in csv.DictReader(f)}
with open(os.path.join(BASE, "sample_marketing_requests.csv"), newline="", encoding="utf-8") as f:
    smr = {r["case_id"]: r for r in csv.DictReader(f)}
cases = {**mr, **smr}

cs = q("case_scopes.sqlite", "SELECT * FROM case_scopes")
scope_to_case = {c["scope_id"]: c["case_id"] for c in cs}
dr = q("delivery_report.sqlite", "SELECT * FROM delivery_report")
del_to_scope = {d["delivery_id"]: d["scope_id"] for d in dr}

orows = q("outcome_reports.sqlite", "SELECT * FROM outcome_reports")
print("=== ALL distinct measurement_definition for stage=outcome ===")
for m, cnt in Counter(o["measurement_definition"] for o in orows if o["stage"] == "outcome").most_common():
    print(f"  [{cnt}] {m}")

print("\n=== Multi outcome rows (stage=outcome, reported_on <= as_of) ===")
by_d = defaultdict(list)
for o in orows:
    if o["stage"] != "outcome":
        continue
    cid = scope_to_case.get(del_to_scope.get(o["delivery_id"]))
    as_of = cases[cid]["as_of"] if cid in cases else "9999-12-31"
    if o["reported_on"] <= as_of:
        by_d[o["delivery_id"]].append(o)

seen_patterns = set()
for did, rows in by_d.items():
    if len(rows) > 1:
        sig = tuple((r["measurement_definition"] or "")[:70] for r in sorted(rows, key=lambda x: (x["reported_on"], x["report_id"])))
        if sig not in seen_patterns:
            seen_patterns.add(sig)
            cid = scope_to_case.get(del_to_scope.get(did))
            ev_req = cases.get(cid, {}).get("success_event")
            print(f"Pattern (did={did}, case={cid}, event_req={ev_req}):")
            for r in sorted(rows, key=lambda x: (x["reported_on"], x["report_id"])):
                print("  ", r["report_id"], r["event"], r["count"], r["reported_on"], r["settles_on"], "|", r["measurement_definition"])

print("\n=== Check secondary_reports multi visible <= as_of ===")
srows = q("secondary_reports.sqlite", "SELECT * FROM secondary_reports")
by_sec = defaultdict(list)
for s in srows:
    cid = scope_to_case.get(del_to_scope.get(s["delivery_id"]))
    as_of = cases[cid]["as_of"] if cid in cases else "9999-12-31"
    if s["reported_on"] <= as_of:
        by_sec[(s["delivery_id"], s["metric"])].append(s)

for k, rows in by_sec.items():
    if len(rows) > 1:
        cid = scope_to_case.get(del_to_scope.get(k[0]))
        print(f"Multi secondary same metric: {k}, case={cid}, req_sec={cases.get(cid,{}).get('secondary_metric')}")
        for r in rows:
            print("  ", r)
