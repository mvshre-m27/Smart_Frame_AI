"""Join clips into multi-shot videos with known cuts. Run: python tools/make_multishot.py"""
import cv2, glob, json, os, random, shutil

W, H, FPS = 640, 360, 30
SHOT_LEN = 60
N_VIDEOS = 10
random.seed(123)

def read_shot(path, n):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = random.randint(0, max(0, total - n))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok: break
        frames.append(cv2.resize(f, (W, H)))
    cap.release()
    return frames

clips = sorted(glob.glob("data/clips/*"))
assert len(clips) >= 3, "Run make_synthetic_clips.py first"
os.makedirs("data/multishot", exist_ok=True)
meta = {}

for i in range(N_VIDEOS):
    k = random.choice([2, 3])
    srcs = random.sample(clips, min(k, len(clips)))
    frames, cuts = [], []
    for s in srcs:
        shot = read_shot(s, SHOT_LEN)
        if len(shot) < 20: continue
        if frames: cuts.append(len(frames))
        frames += shot
    if not cuts: continue
    name = f"ms_{i:02d}"
    out = cv2.VideoWriter(f"data/multishot/{name}.mp4",
                          cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for f in frames: out.write(f)
    out.release()
    meta[name] = {"cuts": cuts, "n_frames": len(frames),
                  "sources": [os.path.basename(s) for s in srcs], "fps": FPS}
    print(name, "cuts at", cuts)

json.dump(meta, open("data/multishot/cuts.json", "w"), indent=2)
os.makedirs("docs", exist_ok=True)
shutil.copy("data/multishot/cuts.json", "docs/cuts.json")
print("saved", len(meta), "videos")
