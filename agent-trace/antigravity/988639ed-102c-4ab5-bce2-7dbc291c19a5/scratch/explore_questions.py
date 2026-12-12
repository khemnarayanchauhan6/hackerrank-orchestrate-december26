import csv, sqlite3, os, re
from collections import Counter

BASE = r"d:\hackerrank-orchestrate-december26\hackerrank-orchestrate-december26\dataset"

with open(os.path.join(BASE, "marketing_requests.csv"), newline="", encoding="utf-8") as f:
    mr = list(csv.DictReader(f))

keywords = [
    "reservation", "block", "signed contribution", "net contribution", "net value",
    "ab-test", "comparison", "isolate", "credit", "edit", "video", "timestamp",
    "opening", "caption", "cropped", "top 76%", "artwork", "clearance",
    "peer", "benchmark", "test", "arm", "deadline", "settle", "pending",
    "stock", "reopen", "at least", "confirmed outcomes", "minimum", "floor",
    "stress", "additional return", "one fewer", "second substitution", "reversed",
    "per $100", "per dollar", "delivery_", "ad_", "scope_"
]
print("=== Keyword frequencies across 500 scored requests ===")
for kw in keywords:
    cnt = sum(1 for r in mr if kw.lower() in r["question"].lower())
    print(f"  {kw:25s}: {cnt}")

print("\n=== Sample questions with special patterns ===")
for pat_name, pat in [
    ("net_value", lambda r: r["objective"] == "net_value"),
    ("max_confirmed_outcomes", lambda r: r["objective"] == "max_confirmed_outcomes"),
    ("operator >=", lambda r: r["secondary_operator"] == ">="),
    ("delivery_ ref", lambda r: "delivery_" in r["question"]),
    ("per arm / test cost", lambda r: "per arm" in r["question"].lower() or "each arm" in r["question"].lower() or "test" in r["question"].lower()),
    ("block / reservation", lambda r: "block" in r["question"].lower() or "reservation" in r["question"].lower()),
    ("crop / artwork / image / photo / still", lambda r: any(w in r["question"].lower() for w in ["artwork", "photo", "still", "image", "crop", "cup", "frame"])),
    ("video / timestamp / segment / opening", lambda r: any(w in r["question"].lower() for w in ["video", "timestamp", "segment", "opening", "seconds", "playback"])),
]:
    matches = [r for r in mr if pat(r)]
    print(f"\n--- {pat_name} ({len(matches)} matches) ---")
    for r in matches[:3]:
        print(f"  {r['case_id']} ({r['campaign_id']}, obj={r['objective']}, bud={r['budget_usd']}, val={r['outcome_value_usd']}, inc={r['incentive_cost_usd']}): {r['question']}")
