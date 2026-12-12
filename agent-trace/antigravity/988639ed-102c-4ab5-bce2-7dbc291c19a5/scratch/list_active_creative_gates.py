import sqlite3, os, csv
BASE = r"d:\hackerrank-orchestrate-december26\hackerrank-orchestrate-december26\dataset"
con = sqlite3.connect(os.path.join(BASE, "ad_limits.sqlite"))
con.row_factory = sqlite3.Row
al = [dict(r) for r in con.execute("SELECT * FROM ad_limits").fetchall()]
con.close()

con = sqlite3.connect(os.path.join(BASE, "case_scopes.sqlite"))
con.row_factory = sqlite3.Row
cs = {r["scope_id"]: dict(r) for r in con.execute("SELECT * FROM case_scopes").fetchall()}
con.close()

con = sqlite3.connect(os.path.join(BASE, "ads.sqlite"))
con.row_factory = sqlite3.Row
ads = {r["ad_id"]: dict(r) for r in con.execute("SELECT * FROM ads").fetchall()}
con.close()

with open(os.path.join(BASE, "marketing_requests.csv"), newline="", encoding="utf-8") as f:
    mr = {r["case_id"]: r for r in csv.DictReader(f)}

by_case = {}
for a in al:
    cid = cs.get(a["scope_id"], {}).get("case_id")
    if cid not in mr: continue
    as_of = mr[cid]["as_of"]
    if a["reported_on"] <= as_of and a["effective_on"] <= as_of:
        r = a["reason"] or ""
        if "handoff" in r.lower() or "cross-check" in r.lower() or "other market" in r.lower() or "cropped" in r.lower() or "top 76%" in r.lower():
            by_case.setdefault(cid, []).append((a["scope_id"], a["ad_id"], a["max_spend_usd"], r))

print("Cases with active creative handoff/gating at <= as_of:", len(by_case))
for cid in sorted(by_case):
    print(f"\n{cid} ({mr[cid]['campaign_id']}): {mr[cid]['question'][:140]}")
    for sid, aid, m, r in by_case[cid]:
        print(f"  {sid} {aid} max={m} media={repr(ads[aid]['media_path'])}")
        print(f"    copy={ads[aid]['ad_copy'][:90]!r} | {r}")
