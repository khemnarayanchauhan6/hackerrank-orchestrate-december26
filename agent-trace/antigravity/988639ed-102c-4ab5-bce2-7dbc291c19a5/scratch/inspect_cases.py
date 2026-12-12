import sqlite3, csv, os

BASE = r"d:\hackerrank-orchestrate-december26\hackerrank-orchestrate-december26\dataset"
def q(db, sql, params=()):
    con = sqlite3.connect(os.path.join(BASE, db))
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute(sql, params).fetchall()]
    con.close()
    return rows

with open(os.path.join(BASE, "marketing_requests.csv"), newline="", encoding="utf-8") as f:
    mr = {r["case_id"]: r for r in csv.DictReader(f)}

for cid in ["case_50", "case_52", "case_59", "case_71", "case_78", "case_46"]:
    print(f"\n================ {cid} ================")
    print("REQ:", mr[cid])
    scopes = q("case_scopes.sqlite", "SELECT * FROM case_scopes WHERE case_id=?", (cid,))
    for s in scopes:
        print("  SCOPE:", s)
        dels = q("delivery_report.sqlite", "SELECT * FROM delivery_report WHERE scope_id=?", (s["scope_id"],))
        for d in dels:
            ad = q("ads.sqlite", "SELECT * FROM ads WHERE ad_id=?", (d["ad_id"],))[0]
            outs = q("outcome_reports.sqlite", "SELECT * FROM outcome_reports WHERE delivery_id=?", (d["delivery_id"],))
            secs = q("secondary_reports.sqlite", "SELECT * FROM secondary_reports WHERE delivery_id=?", (d["delivery_id"],))
            lims = q("ad_limits.sqlite", "SELECT * FROM ad_limits WHERE scope_id=? AND ad_id=?", (s["scope_id"], d["ad_id"]))
            ab = q("ab_tests.sqlite", "SELECT * FROM ab_tests WHERE delivery_id=?", (d["delivery_id"],))
            vsm = q("video_segment_metrics.sqlite", "SELECT * FROM video_segment_metrics WHERE delivery_id=?", (d["delivery_id"],))
            print(f"    DEL {d['delivery_id']} ad={d['ad_id']} ({ad['brand']}, {ad['ad_source']}) spend={d['spend_usd']} media={repr(ad['media_path'])}")
            print(f"      copy={ad['ad_copy'][:120]} | cta={ad['cta']}")
            for o in outs: print("      OUT:", o)
            for se in secs: print("      SEC:", se)
            for l in lims: print("      LIM:", l)
            for a in ab: print("      AB:", a)
            for v in vsm: print("      VSM:", v)
