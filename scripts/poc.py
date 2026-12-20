"""Proof of concept: attention leakage across a shot cut.
Usage: python scripts/poc.py shotA.mp4 shotB.mp4 [--frames 90] [--thr 0.5]
Joins shotA then shotB (true cut at the join), runs saliency with a memory (EMA)
once WITHOUT the cut gate and once WITH it, then writes:
  leakage_plot.png   the plot
  crl_table.csv      one row appended per run (for the results table)
"""
import argparse, csv, os, cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

W, H = 384, 224
_sal = cv2.saliency.StaticSaliencySpectralResidual_create()

def read_frames(path, n):
    cap = cv2.VideoCapture(path); fr = []
    while len(fr) < n:
        ok, f = cap.read()
        if not ok: break
        fr.append(cv2.resize(f, (W, H)))
    cap.release()
    if len(fr) < 20: raise SystemExit(f"{path}: only {len(fr)} frames readable (need >= 20)")
    return fr

def saliency(f):
    ok, m = _sal.computeSaliency(f)
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 8)
    return m / (m.max() + 1e-8)

def hist(f):
    h = cv2.calcHist([cv2.cvtColor(f, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 16], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()

def is_cut(prev, cur, thr=0.5):
    """Shot-cut detector. If cuts are missed, LOWER thr; if false cuts appear, RAISE thr."""
    return cv2.compareHist(hist(prev), hist(cur), cv2.HISTCMP_BHATTACHARYYA) > thr

def run_memory(raw, cuts, gated, a=0.9):
    """EMA memory over saliency maps. gated=True resets the memory at detected cuts."""
    st, maps = None, []
    for t, s in enumerate(raw):
        if st is None or (gated and t in cuts): st = s.copy()
        else: st = a * st + (1 - a) * s
        maps.append(st.copy())
    return maps

def centroid_x(sal, top=0.2):
    m = sal * (sal >= np.quantile(sal, 1 - top))
    return float((m.sum(0) * np.arange(sal.shape[1])).sum() / (m.sum() + 1e-8) / sal.shape[1])

def crop_recovery_lag(xs, target, cut, tol=0.05, need=3, max_lag=30):
    """Frames after the cut until the crop centre is within tol of the per-frame target for `need` frames."""
    n = min(max_lag, len(xs) - cut)
    for k in range(n - need + 1):
        if all(abs(xs[cut + k + j] - target[cut + k + j]) < tol for j in range(need)): return k
    return max_lag

def analyse(frames, thr):
    """Returns raw centroids, ungated centroids, gated centroids, detected cut frames."""
    detected = {t for t in range(1, len(frames)) if is_cut(frames[t - 1], frames[t], thr)}
    raw = [saliency(f) for f in frames]
    x_raw = [centroid_x(s) for s in raw]
    x_no = [centroid_x(s) for s in run_memory(raw, detected, False)]
    x_gate = [centroid_x(s) for s in run_memory(raw, detected, True)]
    return x_raw, x_no, x_gate, detected

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shotA"); ap.add_argument("shotB")
    ap.add_argument("--frames", type=int, default=90, help="frames used from each shot")
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    A, B = read_frames(a.shotA, a.frames), read_frames(a.shotB, a.frames)
    frames, true_cut = A + B, len(A)
    x_raw, x_no, x_gate, det = analyse(frames, a.thr)
    crl_no = crop_recovery_lag(x_no, x_raw, true_cut)
    crl_gate = crop_recovery_lag(x_gate, x_raw, true_cut)
    ok = true_cut in det and len(det) == 1
    print(f"true cut: {true_cut} | detected: {sorted(det)} | {'MATCH' if ok else 'MISMATCH -> adjust thr (step C3)'}")
    print(f"CRL no gate: {crl_no} frames | CRL cut-gated: {crl_gate} frames (lower is better)")

    plt.figure(figsize=(9, 3.5))
    plt.plot(x_raw, alpha=.3, label="per-frame (no memory)")
    plt.plot(x_no, label="EMA, no gate (leaks)")
    plt.plot(x_gate, label="EMA, cut-gated")
    plt.axvline(true_cut, color="k", ls="--", label="true cut")
    for d in det:
        if d != true_cut: plt.axvline(d, color="r", ls=":", alpha=.6)
    plt.xlabel("frame"); plt.ylabel("crop centre x (0-1)")
    plt.title("Attention leakage across a shot cut"); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig("leakage_plot.png", dpi=150); plt.close()
    print("saved leakage_plot.png")

    new = not os.path.exists("crl_table.csv")
    with open("crl_table.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["pair", "true_cut", "detected", "CRL_no_gate", "CRL_gated"])
        w.writerow([f"{os.path.basename(a.shotA)}+{os.path.basename(a.shotB)}", true_cut,
                    " ".join(map(str, sorted(det))), crl_no, crl_gate])
    print("appended a row to crl_table.csv")
