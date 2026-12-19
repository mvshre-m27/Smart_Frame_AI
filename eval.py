"""Run: python eval.py  -> results.csv, results_summary.csv, docs/results.md, docs/leakage_plot.png"""
import cv2, json, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from metrics import *

W, H = 384, 224
THR = 0.5
meta = json.load(open("data/multishot/cuts.json"))
sal_model = cv2.saliency.StaticSaliencySpectralResidual_create()
os.makedirs("docs", exist_ok=True)

def saliency(f):
    ok, m = sal_model.computeSaliency(f)
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 8)
    return m / (m.max() + 1e-8)

def run_memory(raw, cuts, gated, a=0.9):
    st, maps = None, []
    for t, s in enumerate(raw):
        if st is None or (gated and t in cuts): st = s.copy()
        else: st = a * st + (1 - a) * s
        maps.append(st.copy())
    return maps

def hist(f):
    h = cv2.calcHist([cv2.cvtColor(f, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 16], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()

rows, tp, fp, fn, plotted = [], 0, 0, 0, False
for name, m in meta.items():
    cap = cv2.VideoCapture(f"data/multishot/{name}.mp4"); frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(cv2.resize(f, (W, H)))
    true_cuts = set(m["cuts"])
    detected = {t for t in range(1, len(frames))
                if cv2.compareHist(hist(frames[t-1]), hist(frames[t]), cv2.HISTCMP_BHATTACHARYYA) > THR}
    tp += len(detected & true_cuts); fp += len(detected - true_cuts); fn += len(true_cuts - detected)

    raw = [saliency(f) for f in frames]
    x_raw = [centroid_x(s) for s in raw]
    traj = {}
    for label, gated in [("EMA no gate", False), ("EMA cut-gated", True)]:
        maps = run_memory(raw, detected, gated)
        xs = [centroid_x(s) for s in maps]; traj[label] = xs
        crl_c = np.mean([crop_recovery_lag(xs, x_raw, c) for c in true_cuts])
        crl_m = np.mean([cut_recovery_lag(maps, c) for c in true_cuts])
        acc, dist = crop_jitter(xs, true_cuts)
        rows.append(dict(video=name, method=label, CRL_crop=crl_c, CRL_map=crl_m,
                         jitter_acc=acc, path_len=dist, flicker=temporal_flicker(maps, true_cuts)))
    if not plotted:
        plt.figure(figsize=(9, 3.5))
        plt.plot(x_raw, alpha=.3, label="per-frame (no memory)")
        plt.plot(traj["EMA no gate"], label="EMA, no gate (leaks)")
        plt.plot(traj["EMA cut-gated"], label="EMA, cut-gated")
        for c in true_cuts: plt.axvline(c, color="k", ls="--")
        plt.xlabel("frame"); plt.ylabel("crop centre x (0-1)")
        plt.title(f"Attention leakage across cuts ({name})")
        plt.legend(); plt.tight_layout(); plt.savefig("docs/leakage_plot.png", dpi=150); plt.close()
        plotted = True
    print("done", name)

df = pd.DataFrame(rows); df.to_csv("results.csv", index=False)
summary = df.groupby("method")[["CRL_crop", "CRL_map", "jitter_acc", "path_len", "flicker"]].mean().round(3)
summary.to_csv("results_summary.csv")
prec = tp / (tp + fp + 1e-8); rec = tp / (tp + fn + 1e-8)
text = (f"## Results (synthetic multi-shot set, {len(meta)} videos)\n\n{summary.to_markdown()}\n\n"
        f"Cut detector (threshold {THR}): precision={prec:.2f}, recall={rec:.2f} (tp={tp}, fp={fp}, fn={fn})\n\n"
        "Notes: lower CRL / jitter / flicker is better. Flicker is a frame-difference proxy, not flow-warped. "
        "Scenes are procedurally generated; real-footage evaluation is future work.\n")
open("docs/results.md", "w").write(text); print("\n" + text)
