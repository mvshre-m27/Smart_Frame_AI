"""Generates 10 synthetic scenes. Run: python tools/make_synthetic_clips.py"""
import cv2, numpy as np, os

W, H, N, FPS = 640, 360, 90, 30
os.makedirs("data/clips", exist_ok=True)
FRACS = [0.20, 0.80, 0.35, 0.70, 0.15, 0.85, 0.40, 0.65, 0.25, 0.75]

for i in range(10):
    rng = np.random.RandomState(i)
    hue = (i * 18) % 180
    low = rng.rand(9, 16).astype(np.float32)
    tex = cv2.resize(low, (W, H), interpolation=cv2.INTER_CUBIC)
    hsv = np.zeros((H, W, 3), np.uint8)
    hsv[..., 0] = hue
    hsv[..., 1] = 110
    hsv[..., 2] = np.clip(60 + 110 * tex, 0, 255).astype(np.uint8)
    bg = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    obj_col = tuple(int(c) for c in cv2.cvtColor(
        np.uint8([[[(hue + 90) % 180, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
    out = cv2.VideoWriter(f"data/clips/scene_{i:02d}.mp4",
                          cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for t in range(N):
        f = np.roll(bg, t * 2, axis=1).copy()
        cx = int(W * FRACS[i] + 40 * np.sin(t / 12))
        cy = int(H * 0.5 + 25 * np.cos(t / 9))
        cv2.circle(f, (cx, cy), 38, obj_col, -1)
        cv2.circle(f, (cx, cy), 38, (255, 255, 255), 3)
        f = np.clip(f.astype(np.float32) + rng.normal(0, 4, f.shape), 0, 255).astype(np.uint8)
        out.write(f)
    out.release()
    print("saved scene", i)
