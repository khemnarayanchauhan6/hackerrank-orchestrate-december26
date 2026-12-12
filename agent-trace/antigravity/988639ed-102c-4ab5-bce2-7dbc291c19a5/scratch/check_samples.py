import csv, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(r"d:\hackerrank-orchestrate-december26\hackerrank-orchestrate-december26\code")))
from config import AgentConfig
from agent.agent import MarketingBudgetAgent

cfg = AgentConfig()
agent = MarketingBudgetAgent(cfg)
plans, traces, failures = agent.run_all(use_sample_requests=True, output_path=Path(r"C:\Users\khemn\.gemini\antigravity\brain\988639ed-102c-4ab5-bce2-7dbc291c19a5\scratch\sample_pred.csv"))
print("Failures:", failures)

with open(cfg.sample_output_csv, newline="", encoding="utf-8") as f:
    gold = {r["case_id"]: r for r in csv.DictReader(f)}

exact_alloc = 0
exact_unalloc = 0
mismatches = []
for p in plans:
    g = gold[p.case_id]
    g_alloc = sorted([(a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in json.loads(g["allocations_json"])])
    p_alloc = sorted([(a.ad_variant_id, a.scope.scope_id, float(a.allocation_usd)) for a in p.allocations_json])
    g_un = float(g["unallocated_budget_usd"])
    p_un = float(p.unallocated_budget_usd)
    if g_alloc == p_alloc:
        exact_alloc += 1
    else:
        mismatches.append((p.case_id, p_alloc, g_alloc, p_un, g_un))
    if abs(g_un - p_un) < 1e-6:
        exact_unalloc += 1

print(f"Sample exact allocation match: {exact_alloc}/{len(plans)}")
print(f"Sample exact unallocated match: {exact_unalloc}/{len(plans)}")
for cid, pa, ga, pu, gu in mismatches:
    print(f"  MISMATCH {cid}: pred={pa} (un={pu}) vs gold={ga} (un={gu})")
