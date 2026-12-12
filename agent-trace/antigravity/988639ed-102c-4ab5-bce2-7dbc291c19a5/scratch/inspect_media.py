import cv2, os, sqlite3
from PIL import Image
import numpy as np

BASE = r"d:\hackerrank-orchestrate-december26\hackerrank-orchestrate-december26\dataset"

def inspect_img(rel_path):
    p = os.path.join(BASE, rel_path)
    im = Image.open(p).convert("RGB")
    arr = np.array(im)
    h, w, _ = arr.shape
    mean_rgb = arr.mean(axis=(0,1)).round(1).tolist()
    bright_frac = float((arr.mean(axis=2) > 200).mean())
    dark_frac = float((arr.mean(axis=2) < 60).mean())
    print(f"IMG {rel_path}: {w}x{h}, mean_rgb={mean_rgb}, bright={bright_frac:.3f}, dark={dark_frac:.3f}")

for p in [
    "media/nike/air-monarch-on-and-off-field-1362780035846833.jpg",
    "media/nike/air-monarch-work-3422506447952881.jpg",
    "media/chagee/tiramisu-teas-1-1714832280077078-01.jpg",
    "media/chagee/tiramisu-teas-1-1714832280077078-02.jpg",
    "media/amul/nashik-scooping-parlour-1931441694681199.jpg",
]:
    if os.path.exists(os.path.join(BASE, p)):
        inspect_img(p)

def inspect_vid(rel_path, segs_ms):
    p = os.path.join(BASE, rel_path)
    cap = cv2.VideoCapture(p)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur = frames / fps if fps else 0
    print(f"VID {rel_path}: {w}x{h}, fps={fps:.2f}, frames={int(frames)}, dur={dur:.2f}s")
    for s_ms, e_ms in segs_ms:
        mid_ms = (s_ms + e_ms) / 2.0
        cap.set(cv2.CAP_PROP_POS_MSEC, mid_ms)
        ok, frame = cap.read()
        if ok:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Check center luminance, edges, blue channel, motion between start and end
            mean_rgb = rgb.mean(axis=(0,1)).round(1).tolist()
            # check motion diff between s_ms and e_ms
            cap.set(cv2.CAP_PROP_POS_MSEC, s_ms)
            ok1, f1 = cap.read()
            cap.set(cv2.CAP_PROP_POS_MSEC, max(s_ms, e_ms - 100))
            ok2, f2 = cap.read()
            motion = float(np.abs(f1.astype(float) - f2.astype(float)).mean()) if (ok1 and ok2) else -1
            print(f"  seg {s_ms}-{e_ms}ms: mean_rgb={mean_rgb}, motion={motion:.2f}")
    cap.release()

inspect_vid("media/jbl/soundgear-sisters-training-1022795287549995.mp4", [(400, 4400), (31700, 35800)])
