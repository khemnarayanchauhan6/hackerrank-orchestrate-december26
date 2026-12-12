import sys
from pathlib import Path
sys.path.insert(0, str(Path(r"d:\hackerrank-orchestrate-december26\hackerrank-orchestrate-december26\code")))

from config import AgentConfig
from agent.data_loader import DatasetRepository
from agent.client_retrieval import retrieve_client_brief
from agent.performance_analyzer import retrieve_campaign_performance
from agent.creative_analyzer import inspect_creative

cfg = AgentConfig()
repo = DatasetRepository(cfg)

for req in repo.requests:
    brief = retrieve_client_brief(repo, req.case_id)
    handoff_lims = [
        l for l in brief["active_ad_limits"]
        if any(k in l["reason"].lower() for k in ("handoff", "cross-check", "cleared render", "other market"))
    ]
    if not handoff_lims:
        continue
    perf = retrieve_campaign_performance(repo, req.case_id)
    lim_map = {(l["scope_id"], l["ad_id"]): l for l in brief["active_ad_limits"]}
    results = []
    for d in perf["eligible_deliveries"]:
        lim = lim_map.get((d["scope_id"], d["ad_id"]))
        if not lim:
            continue
        cre = inspect_creative(repo, cfg, None, ad_id=d["ad_id"], delivery_id=d["delivery_id"], as_of=req.as_of, limit_reason=lim["reason"])
        results.append((d["ad_id"], d["delivery_id"], cre["clearance_check"]["cleared"], cre["clearance_check"]["issues"]))
    cleared_cnt = sum(1 for r in results if r[2])
    print(f"{req.case_id} ({req.campaign_id}): cleared={cleared_cnt}/{len(results)} | reason={handoff_lims[0]['reason'][:95]}")
    for r in results:
        print(f"   {r[0]} ({r[1]}): cleared={r[2]} issues={r[3]}")
