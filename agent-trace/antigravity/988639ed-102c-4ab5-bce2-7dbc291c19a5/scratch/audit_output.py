import csv, json, sys
from pathlib import Path
from collections import Counter

ROOT = Path(r"d:\hackerrank-orchestrate-december26\hackerrank-orchestrate-december26")
sys.path.insert(0, str(ROOT / "code"))

from config import AgentConfig
from agent.data_loader import DatasetRepository

cfg = AgentConfig()
repo = DatasetRepository(cfg)

with open(ROOT / "output.csv", newline="", encoding="utf-8") as f:
    out_rows = {r["case_id"]: r for r in csv.DictReader(f)}

print("Total output rows:", len(out_rows))
print("Exact case_id match:", set(out_rows.keys()) == set(repo.requests_by_id.keys()))

# Check unallocated / zero-allocation cases
zero_alloc = []
for cid, row in out_rows.items():
    allocs = json.loads(row["allocations_json"])
    if not allocs:
        zero_alloc.append((cid, repo.requests_by_id[cid].budget_usd, row["rationale"]))
print(f"\nZero-allocation cases: {len(zero_alloc)}")
for cid, bud, rat in zero_alloc[:20]:
    print(f"  {cid} (budget=${bud}): {rat[:140]}")

# Check creative_recommendations_json distribution
cre_cnt = sum(1 for r in out_rows.values() if json.loads(r["creative_recommendations_json"]))
comp_cnt = sum(1 for r in out_rows.values() if json.loads(r["comparisons_json"]))
print(f"\nCases with creative_recommendations_json: {cre_cnt}/500")
print(f"Cases with comparisons_json: {comp_cnt}/500")

# Check net_value and max_confirmed_outcomes cases
for obj in ("net_value", "max_confirmed_outcomes"):
    subset = [r for r in repo.requests if r.objective == obj]
    print(f"\n=== Objective {obj} ({len(subset)} cases) ===")
    for req in subset[:6]:
        row = out_rows[req.case_id]
        print(f"  {req.case_id} bud={req.budget_usd} alloc={row['allocations_json']} unalloc={row['unallocated_budget_usd']}")
        print(f"    dm={row['decision_metrics_json'][:220]}")
        print(f"    q={req.question[:150]}")

# Check proposed comparisons
prop_cases = []
for cid, row in out_rows.items():
    comps = json.loads(row["comparisons_json"])
    for c in comps:
        if c["status"] == "proposed":
            prop_cases.append((cid, c))
print(f"\nProposed comparisons count: {len(prop_cases)}")
for cid, c in prop_cases[:8]:
    print(f"  {cid}: est={c.get('estimated_cost_usd')} avail={c.get('available_for_test_usd')} fits_b={c.get('fits_budget')} fits_d={c.get('fits_deadline')} arms={c.get('arms')}")
