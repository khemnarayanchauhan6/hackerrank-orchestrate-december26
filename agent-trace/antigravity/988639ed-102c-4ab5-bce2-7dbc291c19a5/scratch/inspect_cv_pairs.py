import cv2, os, sqlite3
import numpy as np
from PIL import Image

BASE = r"d:\hackerrank-orchestrate-december26\hackerrank-orchestrate-december26\dataset"

def img_stats(rel):
    p = os.path.join(BASE, rel)
    if not os.path.exists(p):
        return {"missing": True}
    arr = np.array(Image.open(p).convert("RGB"))
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    h, w, _ = arr.shape
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 80, 180)
    # Color masks
    purple_mask = (hsv[:,:,0] >= 120) & (hsv[:,:,0] <= 155) & (hsv[:,:,1] > 40)
    green_mask = (hsv[:,:,0] >= 35) & (hsv[:,:,0] <= 85) & (hsv[:,:,1] > 40)
    blue_mask = (hsv[:,:,0] >= 95) & (hsv[:,:,0] <= 125) & (hsv[:,:,1] > 40)
    dark_mask = arr.mean(axis=2) < 60
    light_mask = arr.mean(axis=2) > 200
    center = arr[h//4:3*h//4, w//4:3*w//4]
    return {
        "w": w, "h": h,
        "mean_rgb": [round(float(x),1) for x in arr.mean(axis=(0,1))],
        "center_mean_rgb": [round(float(x),1) for x in center.mean(axis=(0,1))],
        "bright_frac": round(float(light_mask.mean()), 3),
        "dark_frac": round(float(dark_mask.mean()), 3),
        "center_dark_frac": round(float((center.mean(axis=2) < 80).mean()), 3),
        "purple_frac": round(float(purple_mask.mean()), 3),
        "green_frac": round(float(green_mask.mean()), 3),
        "blue_frac": round(float(blue_mask.mean()), 3),
        "edge_density": round(float((edges > 0).mean()), 3),
    }

pairs = [
    ("Nike white vs black", [
        "media/nike/air-monarch-on-and-off-field-1362780035846833.jpg",
        "media/nike/air-monarch-work-3422506447952881.jpg",
    ]),
    ("Apple dark vs silver", [
        "media/apple/android-trade-in-1059952120380116.jpg",
        "media/apple/iphone-trade-in-1446205074020714.jpg",
    ]),
    ("CHAGEE oolong vs matcha", [
        "media/chagee/tiramisu-teas-1-1714832280077078-01.jpg",
        "media/chagee/tiramisu-teas-1-1714832280077078-02.jpg",
        "media/chagee/tiramisu-teas-1-1714832280077078-03.jpg",
    ]),
    ("Stripe purple vs checkout", [
        "media/stripe/get-paid-without-code-954052993221562.jpg",
        "media/stripe/share-a-payment-link-1687311075498448.jpg",
    ]),
    ("Ramp ownership vs visibility", [
        "media/ramp/ai-cost-ownership-2699190287187759.jpg",
        "media/ramp/ai-spend-visibility-2989588154829248.jpg",
    ]),
]
for title, paths in pairs:
    print(f"=== {title} ===")
    for p in paths:
        print(" ", p, "->", img_stats(p))
