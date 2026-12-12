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
        if any(k in l["reason"].lower() for k in ("handoff", "cross-check"))
    ]
    if not handoff_lims:
        continue
    perf = retrieve_campaign_performance(repo, req.case_id)
    lim_map = {(l["scope_id"], l["ad_id"]): l for l in brief["active_ad_limits"]}
    cleared_list = []
    details = []
    for d in perf["eligible_deliveries"]:
        lim = lim_map.get((d["scope_id"], d["ad_id"]))
        if not lim:
            continue
        cre = inspect_creative(repo, cfg, None, ad_id=d["ad_id"], delivery_id=d["delivery_id"], as_of=req.as_of, limit_reason=lim["reason"])
        cleared_list.append(cre["clearance_check"]["cleared"])
        mi = cre["media_inspection"]
        vsegs = cre["video_segments"]
        seg_range = f"{vsegs[0]['timestamp_range']}..{vsegs[-1]['timestamp_range']}" if vsegs else "none"
        v_vis = mi["video"]["segment_visuals"] if mi.get("video") else []
        mot = [s.get("motion_score") for s in v_vis]
        blu = [s.get("blue_fraction") for s in v_vis]
        imgs = mi.get("images", [])
        im_sig = (imgs[0].get("purple_fraction"), imgs[0].get("green_fraction"), imgs[0].get("center_dark_fraction"), imgs[0].get("edge_density")) if imgs else None
        details.append(f"  {d['ad_id']} ({d['delivery_id']}): cta={cre['cta']!r} media={mi['media_paths']} seg={seg_range} mot={mot} blu={blu} img={im_sig} copy={cre['ad_copy'][:60]!r}")
    if all(cleared_list) and len(cleared_list) >= 2:
        print(f"\n{req.case_id} ({req.campaign_id}): {handoff_lims[0]['reason']}")
        for det in details:
            print(det)
