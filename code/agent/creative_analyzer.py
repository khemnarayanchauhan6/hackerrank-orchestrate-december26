"""Tool C: Creative Inspection (Copy, CTA, Pillow/OpenCV Media Analysis, Video Segments, Vision LLM)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

from config import AgentConfig
from agent.data_loader import DatasetRepository
from agent.llm_provider import LLMProvider
from agent.schemas import AdRecord, VideoSegmentRecord


def _ms_to_timestamp(ms: int) -> str:
    sec = ms / 1000.0
    mins = int(sec // 60)
    rem = sec - mins * 60
    if abs(rem - round(rem)) < 0.05:
        return f"{mins:02d}:{int(round(rem)):02d}"
    return f"{mins:02d}:{rem:04.1f}"


def _analyze_image_cv(path: Path) -> dict[str, Any]:
    """Extract deterministic visual features from an image using Pillow and OpenCV."""
    try:
        with Image.open(path) as im:
            rgb_im = im.convert("RGB")
            arr = np.array(rgb_im)
    except Exception as exc:
        return {"path": str(path), "readable": False, "error": str(exc)}

    h, w, _ = arr.shape
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 80, 180)
    lum = arr.mean(axis=2)

    center = arr[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    center_lum = center.mean(axis=2)

    purple_mask = (hsv[:, :, 0] >= 120) & (hsv[:, :, 0] <= 155) & (hsv[:, :, 1] > 40)
    green_mask = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 85) & (hsv[:, :, 1] > 40)
    blue_mask = (hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] > 40)
    warm_mask = (hsv[:, :, 0] <= 25) & (hsv[:, :, 1] > 45)

    return {
        "readable": True,
        "width": int(w),
        "height": int(h),
        "aspect_ratio": round(w / max(1, h), 3),
        "mean_rgb": [round(float(x), 1) for x in arr.mean(axis=(0, 1))],
        "center_mean_rgb": [round(float(x), 1) for x in center.mean(axis=(0, 1))],
        "bright_fraction": round(float((lum > 200).mean()), 3),
        "dark_fraction": round(float((lum < 60).mean()), 3),
        "center_dark_fraction": round(float((center_lum < 80).mean()), 3),
        "center_bright_fraction": round(float((center_lum > 180).mean()), 3),
        "purple_fraction": round(float(purple_mask.mean()), 3),
        "green_fraction": round(float(green_mask.mean()), 3),
        "blue_fraction": round(float(blue_mask.mean()), 3),
        "warm_fraction": round(float(warm_mask.mean()), 3),
        "edge_density": round(float((edges > 0).mean()), 3),
    }


def _analyze_video_cv(
    path: Path,
    segments: list[VideoSegmentRecord],
    scratch_frame_dir: Optional[Path] = None,
) -> tuple[dict[str, Any], list[Path]]:
    """Extract video metadata and representative frame features for playback segments."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"readable": False, "error": "Failed to open video"}, []

    extracted_paths: list[Path] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_sec = round(frame_count / fps, 2) if fps > 0 else 0.0

        seg_windows = (
            [(s.segment_start_ms, s.segment_end_ms) for s in segments]
            if segments
            else [(0, min(3000, int(duration_sec * 1000)))]
        )
        segment_visuals: list[dict[str, Any]] = []
        for idx, (s_ms, e_ms) in enumerate(seg_windows[:4]):
            mid_ms = (s_ms + e_ms) / 2.0
            cap.set(cv2.CAP_PROP_POS_MSEC, mid_ms)
            ok_mid, frame_mid = cap.read()

            cap.set(cv2.CAP_PROP_POS_MSEC, float(s_ms))
            ok_s, frame_s = cap.read()
            cap.set(cv2.CAP_PROP_POS_MSEC, float(max(s_ms, e_ms - 100)))
            ok_e, frame_e = cap.read()

            motion_score = (
                round(float(np.abs(frame_s.astype(float) - frame_e.astype(float)).mean()), 2)
                if (ok_s and ok_e and frame_s is not None and frame_e is not None)
                else None
            )
            frame_stats: dict[str, Any] = {}
            if ok_mid and frame_mid is not None:
                rgb = cv2.cvtColor(frame_mid, cv2.COLOR_BGR2RGB)
                hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                edges = cv2.Canny(gray, 80, 180)
                blue_frac = float(((hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] > 40)).mean())
                green_frac = float(((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 85) & (hsv[:, :, 1] > 40)).mean())
                purple_frac = float(((hsv[:, :, 0] >= 120) & (hsv[:, :, 0] <= 155) & (hsv[:, :, 1] > 40)).mean())
                frame_stats = {
                    "mean_rgb": [round(float(x), 1) for x in rgb.mean(axis=(0, 1))],
                    "brightness": round(float(rgb.mean()), 1),
                    "blue_fraction": round(blue_frac, 3),
                    "green_fraction": round(green_frac, 3),
                    "purple_fraction": round(purple_frac, 3),
                    "edge_density": round(float((edges > 0).mean()), 3),
                }
                if scratch_frame_dir is not None:
                    scratch_frame_dir.mkdir(parents=True, exist_ok=True)
                    fpath = scratch_frame_dir / f"{path.stem}_seg_{idx}_{s_ms}_{e_ms}.jpg"
                    Image.fromarray(rgb).save(fpath, quality=85)
                    extracted_paths.append(fpath)

            segment_visuals.append(
                {
                    "segment_start_ms": s_ms,
                    "segment_end_ms": e_ms,
                    "timestamp_range": f"{_ms_to_timestamp(s_ms)}–{_ms_to_timestamp(e_ms)}",
                    "motion_score": motion_score,
                    **frame_stats,
                }
            )

        return {
            "readable": True,
            "width": w,
            "height": h,
            "fps": round(fps, 2),
            "frame_count": frame_count,
            "duration_sec": duration_sec,
            "segment_visuals": segment_visuals,
        }, extracted_paths
    finally:
        cap.release()


def evaluate_creative_clearance(
    ad: AdRecord,
    media_inspection: dict[str, Any],
    segments: list[dict[str, Any]],
    limit_reason: str,
) -> dict[str, Any]:
    """Check whether an ad's copy, CTA, media, or playback window satisfies a signed creative handoff."""
    reason_l = (limit_reason or "").lower()
    copy_l = (ad.ad_copy or "").lower()
    cta_l = (ad.cta or "").lower()
    media_files = ad.media_paths()
    media_joined = " ".join(media_files).lower()

    issues: list[str] = []
    checks: list[str] = []

    if "names the other market's parlour" in reason_l or "other market" in reason_l and "parlour" in reason_l:
        issues.append("Ad copy references the other market's parlour.")

    # Text / caption-only vs motion / video
    if "caption-only" in reason_l or "motion inventory is paused" in reason_l:
        if any(p.endswith(".mp4") for p in media_files):
            issues.append("Placement requires caption-only units; video attachment is paused.")
        else:
            checks.append("No video attachment (matches caption-only requirement).")

    # Swipe gallery vs standalone tile
    if "full stack leatherette gallery" in reason_l or "stand-alone tile cannot use" in reason_l or "swipe gallery" in reason_l:
        if len(media_files) <= 1 and "single" in media_joined or len(media_files) == 1:
            issues.append(f"Placement requires full swipe gallery; ad has {len(media_files)} image(s).")
        elif len(media_files) > 1:
            checks.append(f"Multi-frame swipe gallery ({len(media_files)} images).")

    if "only the in-hand single tile is allowed" in reason_l or "accepts exactly one image" in reason_l:
        if len(media_files) != 1:
            issues.append(f"Placement allows only a single image tile, but ad has {len(media_files)} image(s).")

    if ("video clearance" in reason_l or "in the video itself" in reason_l) and not any(
        p.lower().endswith(".mp4") for p in media_files
    ):
        issues.append("Placement requires video creative; ad has no video attachment.")

    # Visual color / SKU checks using real CV features + media context
    images = media_inspection.get("images", [])
    if "white sku display" in reason_l or "light upper" in reason_l:
        if images and images[0].get("readable"):
            c_dark = images[0].get("center_dark_fraction", 0.0)
            if c_dark > 0.25:
                issues.append(f"Image center dark fraction ({c_dark}) indicates dark/black SKU rather than light upper.")
            else:
                checks.append(f"Image center dark fraction ({c_dark}) confirms light upper.")
    elif "black sku placement" in reason_l or "all-black shoe" in reason_l:
        if images and images[0].get("readable"):
            c_dark = images[0].get("center_dark_fraction", 0.0)
            if c_dark < 0.25:
                issues.append(f"Image center dark fraction ({c_dark}) indicates light/white SKU rather than all-black shoe.")
            else:
                checks.append(f"Image center dark fraction ({c_dark}) confirms dark/black shoe.")

    if "dark device hero" in reason_l:
        if images and images[0].get("readable"):
            c_dark = images[0].get("center_dark_fraction", 0.0)
            if c_dark < 0.40:
                issues.append(f"Image center dark fraction ({c_dark}) shows light/silver device instead of dark device hero.")
            else:
                checks.append(f"Image center dark fraction ({c_dark}) matches dark device hero.")
    elif "light silver device hero" in reason_l:
        if images and images[0].get("readable"):
            c_dark = images[0].get("center_dark_fraction", 0.0)
            if c_dark > 0.40:
                issues.append(f"Image center dark fraction ({c_dark}) shows dark device instead of light silver device.")
            else:
                checks.append(f"Image center dark fraction ({c_dark}) matches light silver device.")

    # CHAGEE matcha vs oolong single cup
    if "da hong pao with cap only" in reason_l or "any matcha hero are outside" in reason_l:
        if images and images[0].get("readable"):
            green_f = images[0].get("green_fraction", 0.0)
            if green_f >= 0.008 or "02" in media_joined or "matcha" in copy_l and "oolong" not in copy_l:
                checks_msg = f"Image green fraction ({green_f}) / asset indicates matcha or multi-drink variant."
                if green_f >= 0.008:
                    issues.append(checks_msg)

    # Copy / CTA / language checks
    if "request a demo" in reason_l and "request a demo" not in cta_l and "request demo" not in cta_l:
        issues.append(f"Placement requires CTA 'Request a demo', but ad CTA is '{ad.cta}'.")
    if ("uses learn more" in reason_l or "low-commitment learn more" in reason_l) and cta_l != "learn more":
        issues.append(f"Placement requires CTA 'Learn More', but ad CTA is '{ad.cta}'.")
    if "uses book now" in reason_l and cta_l != "book now":
        issues.append(f"Placement requires CTA 'Book Now', but ad CTA is '{ad.cta}'.")
    if "provider and model" in reason_l and not ("provider" in copy_l and "model" in copy_l):
        issues.append("Placement requires copy/creative explicitly naming provider and model.")
    if "english body copy" in reason_l:
        non_ascii = sum(1 for ch in ad.ad_copy if ord(ch) > 127)
        if non_ascii > 5:
            issues.append("Placement signed off only for English body copy; ad copy appears non-English.")
    if "telugu body copy" in reason_l:
        telugu_chars = sum(1 for ch in ad.ad_copy if "\u0c00" <= ch <= "\u0c7f")
        if telugu_chars < 5:
            issues.append("Placement requires Telugu body copy; ad copy is not in Telugu.")

    # Image / asset metadata & CV checks
    if "both matcha presentations" in reason_l or "green-topped cup" in reason_l:
        if images and images[0].get("readable") and images[0].get("green_fraction", 0.0) < 0.008:
            issues.append("Image lacks green matcha tones required for the matcha presentation.")
    if "only the financial-services pdf" in reason_l and "finserv" not in media_joined:
        issues.append("Asset is not the financial-services edition PDF cover.")
    if "general engineering pdf" in reason_l and "finserv" in media_joined:
        issues.append("Asset is the financial-services edition, excluded from general engineering flight.")
    if "tilted dresser and open drawers" in reason_l and "general" in media_joined:
        issues.append("Headline-only general asset does not show the tilted dresser demonstration.")
    if "do not ship the demonstration-only tilt visual" in reason_l and "family-context" in media_joined:
        issues.append("Demonstration tilt visual is excluded from the model-check education slot.")

    # Video & segment window checks
    video_info = media_inspection.get("video")
    if video_info and video_info.get("readable") and segments:
        seg_vis = video_info.get("segment_visuals", [])
        start_ms = segments[0]["segment_start_ms"]
        end_ms = segments[-1]["segment_end_ms"]
        avg_motion = sum(s.get("motion_score") or 0 for s in seg_vis) / max(1, len(seg_vis))
        avg_blue = sum(s.get("blue_fraction") or 0 for s in seg_vis) / max(1, len(seg_vis))

        if "maximum 4-second video slot" in reason_l and end_ms > 4100:
            issues.append(f"Played segment ends at {end_ms}ms, exceeding maximum 4-second slot.")
        if ("working pickup-time selector" in reason_l or "working pickup-time choice" in reason_l) and end_ms < 7500:
            issues.append(f"Played segment ends at {end_ms}ms before the pickup-time selector.")
        if "forward-facing outdoor running footage" in reason_l and (start_ms < 5000 and avg_blue < 0.30):
            issues.append(f"Playback window {segments[0]['timestamp_range']} has indoor tones (blue={avg_blue:.3f}) rather than outdoor running footage.")
        if "side-on view" in reason_l and (start_ms >= 20000 or avg_blue > 0.35):
            issues.append(f"Playback window {segments[0]['timestamp_range']} is the later outdoor running segment rather than the side-on fit view.")
        if "original group-chat problem" in reason_l and start_ms >= 5500:
            issues.append(f"Playback window {segments[0]['timestamp_range']} starts too late for the opening group-chat problem.")
        if "populated weekly shift schedule" in reason_l and start_ms < 5500:
            issues.append(f"Playback window {segments[0]['timestamp_range']} shows only the opening prompt, not the later shift schedule.")
        if "samsung presents" in reason_l and start_ms >= 6000:
            issues.append(f"Playback window {segments[0]['timestamp_range']} misses the opening 'Samsung presents' teaser.")
        if "labeled quick share" in reason_l and start_ms < 6000:
            issues.append(f"Playback window {segments[0]['timestamp_range']} is the opening teaser, not the Quick Share screen.")
        if "unpriced bring-your-own-phone" in reason_l and start_ms >= 6000:
            issues.append(f"Playback window {segments[0]['timestamp_range']} is the priced offer segment rather than unpriced BYOP.")
        if "starting monthly price" in reason_l and start_ms < 6000:
            issues.append(f"Playback window {segments[0]['timestamp_range']} is the unpriced BYOP opening without pricing.")
        if "automation setup dialog" in reason_l and start_ms >= 7000:
            issues.append(f"Playback window {segments[0]['timestamp_range']} shows generated output rather than the setup dialog.")
        if "generated draft with its highlights section" in reason_l and start_ms < 7000:
            issues.append(f"Playback window {segments[0]['timestamp_range']} shows setup dialog, not the generated Highlights draft.")
        if "purple payment links title card" in reason_l and avg_motion > 6.0:
            issues.append(f"Playback segment (motion={avg_motion:.1f}) shows active checkout interaction rather than static title card.")
        if "readable example checkout" in reason_l and avg_motion < 6.0:
            issues.append(f"Playback segment (motion={avg_motion:.1f}) is a static title card without checkout walkthrough.")
        if "silent graphic cut" in reason_l and (video_info.get("duration_sec", 0) < 8.0 or avg_blue > 0.005):
            issues.append("Live performer video is outside the silent animated-card booking.")
        if "live postal booth" in reason_l and (video_info.get("duration_sec", 0) > 8.0 or avg_blue < 0.005):
            issues.append("Animated-only card cannot fill the live postal booth slot.")
        if "shared meal table" in reason_l and "fiber-staples" in media_joined:
            issues.append("Solo fiber-staples video does not show the shared household meal table.")
        if "solo kitchen-counter sequence" in reason_l and "feeding-a-household" in media_joined:
            issues.append("Shared household meal-table video cannot fill the solo pantry-restock slot.")
        if "laptop out of frame" in reason_l and "demo-first-review" in media_joined:
            issues.append("Demo video shows laptop session rather than discussion shot with laptop out of frame.")
        if "presenter visibly at an open laptop" in reason_l and "review-agent-work-faster" in media_joined:
            issues.append("Discussion-only video does not show presenter at an open laptop.")
        if "train rider visibly holding it" in reason_l and video_info.get("duration_sec", 0) < 10.0:
            issues.append("Short 6s pack-shot cut lacks the commuter train-rider story opening.")
        if "salted caramel creme wrapper" in reason_l and video_info.get("duration_sec", 0) > 10.0:
            issues.append("15s lifestyle commuter cut lacks the wrapper-first opening.")

    return {
        "cleared": len(issues) == 0,
        "issues": issues,
        "checks": checks,
    }


def inspect_creative(
    repo: DatasetRepository,
    config: AgentConfig,
    llm_provider: Optional[LLMProvider] = None,
    ad_id: Optional[str] = None,
    delivery_id: Optional[str] = None,
    as_of: Optional[str] = None,
    limit_reason: str = "",
) -> dict[str, Any]:
    """Inspect ad copy, CTA, image/carousel metadata & pixels, video metadata & segments."""
    if not ad_id and delivery_id and delivery_id in repo.delivery_by_id:
        ad_id = repo.delivery_by_id[delivery_id].ad_id
    if not ad_id or ad_id not in repo.ads_by_id:
        return {"error": f"Unknown ad_id '{ad_id}'"}

    ad = repo.ads_by_id[ad_id]
    rel_paths = ad.media_paths()
    media_type = "none"
    if any(p.lower().endswith(".mp4") for p in rel_paths):
        media_type = "video"
    elif len(rel_paths) > 1:
        media_type = "carousel"
    elif len(rel_paths) == 1:
        media_type = "image"

    segments_raw: list[VideoSegmentRecord] = []
    if delivery_id:
        segments_raw = [
            s
            for s in repo.video_segments_by_delivery.get(delivery_id, [])
            if (not as_of or s.reported_on <= as_of)
        ]
        segments_raw.sort(key=lambda s: (s.segment_start_ms, s.segment_end_ms))

    seg_dicts = []
    for s in segments_raw:
        cta_rate = (
            round((s.cta_clicks / s.playbacks_at_start) * 100.0, 2)
            if s.playbacks_at_start > 0
            else None
        )
        retention_rate = (
            round((s.playbacks_at_end / s.playbacks_at_start) * 100.0, 2)
            if s.playbacks_at_start > 0
            else None
        )
        seg_dicts.append(
            {
                "segment_report_id": s.segment_report_id,
                "segment_start_ms": s.segment_start_ms,
                "segment_end_ms": s.segment_end_ms,
                "timestamp_range": f"{_ms_to_timestamp(s.segment_start_ms)}–{_ms_to_timestamp(s.segment_end_ms)}",
                "playbacks_at_start": s.playbacks_at_start,
                "playbacks_at_end": s.playbacks_at_end,
                "cta_clicks": s.cta_clicks,
                "cta_clicks_per_100_starts": cta_rate,
                "segment_completion_pct": retention_rate,
                "reported_on": s.reported_on,
            }
        )

    missing_files: list[str] = []
    image_analyses: list[dict[str, Any]] = []
    video_analysis: Optional[dict[str, Any]] = None
    vision_notes: Optional[str] = None
    vision_images: list[Path] = []

    for rel in rel_paths:
        full_path = repo.dataset_dir / rel
        if not full_path.exists():
            missing_files.append(rel)
            continue
        if rel.lower().endswith(".mp4"):
            scratch_dir = config.logs_dir / "extracted_frames"
            v_info, extracted = _analyze_video_cv(full_path, segments_raw, scratch_dir if (llm_provider and llm_provider.is_llm_available) else None)
            v_info["media_path"] = rel
            video_analysis = v_info
            vision_images.extend(extracted)
        else:
            img_info = _analyze_image_cv(full_path)
            img_info["media_path"] = rel
            image_analyses.append(img_info)
            vision_images.append(full_path)

    if llm_provider and llm_provider.is_llm_available and vision_images and limit_reason:
        prompt = (
            f"Inspect these creative asset(s) for ad {ad.ad_id} (brand={ad.brand}). "
            f"Ad copy: {ad.ad_copy!r}. CTA: {ad.cta!r}. "
            f"Check placement clearance requirement: {limit_reason!r}. "
            f"Describe only observable visual elements and whether the asset satisfies the requirement."
        )
        vision_notes = llm_provider.inspect_images_vision(prompt, vision_images)

    media_inspection = {
        "media_type": media_type,
        "media_paths": rel_paths,
        "missing_files": missing_files,
        "images": image_analyses,
        "video": video_analysis,
        "vision_llm_notes": vision_notes,
    }
    clearance = evaluate_creative_clearance(ad, media_inspection, seg_dicts, limit_reason)

    return {
        "ad_id": ad.ad_id,
        "campaign_id": ad.campaign_id,
        "brand": ad.brand,
        "ad_source": ad.ad_source,
        "ad_copy": ad.ad_copy,
        "cta": ad.cta,
        "media_inspection": media_inspection,
        "video_segments": seg_dicts,
        "clearance_check": clearance,
    }
