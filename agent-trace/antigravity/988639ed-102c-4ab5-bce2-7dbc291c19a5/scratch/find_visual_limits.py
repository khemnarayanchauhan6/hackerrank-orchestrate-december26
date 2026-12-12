import sqlite3, csv, os

BASE = r"d:\hackerrank-orchestrate-december26\hackerrank-orchestrate-december26\dataset"
def q(db, sql, params=()):
    con = sqlite3.connect(os.path.join(BASE, db))
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute(sql, params).fetchall()]
    con.close()
    return rows

al = q("ad_limits.sqlite", "SELECT * FROM ad_limits")
cs = {c["scope_id"]: c for c in q("case_scopes.sqlite", "SELECT * FROM case_scopes")}
dr = q("delivery_report.sqlite", "SELECT * FROM delivery_report")
ads = {a["ad_id"]: a for a in q("ads.sqlite", "SELECT * FROM ads")}

# Find all ad_limits with creative/slot/visual/motion/crop/image/video/caption requirements
visual_kws = ["view", "footage", "still", "photo", "image", "gallery", "tile", "crop", "black", "white", "caption-only", "motion", "booth", "graphic", "calendar", "consideration", "selector", "cup", "swoosh", "upper"]
seen = set()
for a in al:
    r = (a["reason"] or "").lower()
    if any(k in r for k in visual_kws):
        cid = cs.get(a["scope_id"], {}).get("case_id")
        key = (cid, a["ad_id"], a["reason"][:80])
        if key not in seen:
            seen.add(key)
            print(f"{cid} | {a['scope_id']} | {a['ad_id']} | eff={a['effective_on']} | max={a['max_spend_usd']} | media={ads.get(a['ad_id'],{}).get('media_path')}")
            print(f"   REASON: {a['reason']}")
