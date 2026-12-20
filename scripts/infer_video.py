"""Side-by-side demo video: left = memory WITHOUT cut gate, right = memory WITH cut gate.
Usage: python scripts/infer_video.py shotA.mp4 shotB.mp4 [--out demo.mp4] [--frames 90] [--thr 0.5]
Needs scripts/poc.py and scripts/reframe.py next to it."""
import argparse, os, sys, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poc import read_frames, analyse
from reframe import draw_panel

DW, DH = 640, 360          # display size of each panel
ap = argparse.ArgumentParser()
ap.add_argument("shotA"); ap.add_argument("shotB")
ap.add_argument("--out", default="demo.mp4"); ap.add_argument("--frames", type=int, default=90); ap.add_argument("--thr", type=float, default=0.5); ap.add_argument("--fps", type=int, default=30)
a = ap.parse_args()

small = read_frames(a.shotA, a.frames) + read_frames(a.shotB, a.frames)   # 384x224, used for saliency
x_raw, x_no, x_gate, det = analyse(small, a.thr)
big = []                                                                  # same frames at display size
for p in (a.shotA, a.shotB):
    cap = cv2.VideoCapture(p); n = 0
    while n < a.frames:
        ok, f = cap.read()
        if not ok: break
        big.append(cv2.resize(f, (DW, DH))); n += 1
    cap.release()

out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (DW * 2, DH + 30))
for t, f in enumerate(big):
    l = draw_panel(f, x_no[t], "No cut gate (leaks)", (0, 0, 255))
    r = draw_panel(f, x_gate[t], "Cut-gated (SmartFrame idea)", (0, 200, 0))
    bar = np.zeros((30, DW * 2, 3), np.uint8)
    note = "CUT" if t in det else ""
    cv2.putText(bar, f"frame {t}  {note}  | box = vertical 9:16 crop | weights not final", (10, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    out.write(np.vstack([np.hstack([l, r]), bar]))
out.release()
print("saved", a.out, "| detected cuts:", sorted(det))
