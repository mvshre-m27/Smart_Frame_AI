import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

def cc(p, g):
    p = (p - p.mean()) / (p.std() + 1e-8); g = (g - g.mean()) / (g.std() + 1e-8)
    return float((p * g).mean())

def nss(p, fix):
    p = (p - p.mean()) / (p.std() + 1e-8)
    return float(p[fix > 0].mean()) if (fix > 0).any() else float("nan")

def sim(p, g):
    p = p / (p.sum() + 1e-8); g = g / (g.sum() + 1e-8)
    return float(np.minimum(p, g).sum())

def binarize(sal, top=0.2):
    return sal >= np.quantile(sal, 1 - top)

def boundary(m):
    m = m.astype(bool)
    return m & ~binary_erosion(m)

def centroid_x(sal, top=0.2):
    m = sal * binarize(sal, top)
    return float((m.sum(0) * np.arange(sal.shape[1])).sum() / (m.sum() + 1e-8) / sal.shape[1])

def bf_and_bd(sal, gt_mask, tol=3, top=0.2):
    pb, gb = boundary(binarize(sal, top)), boundary(gt_mask > 0.5)
    if pb.sum() == 0 or gb.sum() == 0: return float("nan"), float("nan")
    dg, dp = distance_transform_edt(~gb), distance_transform_edt(~pb)
    prec, rec = (dg[pb] <= tol).mean(), (dp[gb] <= tol).mean()
    bf = 2 * prec * rec / (prec + rec + 1e-8)
    bd = 0.5 * (dg[pb].mean() + dp[gb].mean())
    return float(bf), float(bd)

def temporal_flicker(maps, cuts):
    """PROXY: mean abs change between consecutive maps, skipping cut frames (not flow-warped)."""
    cuts = set(cuts); v = []
    for t in range(1, len(maps)):
        if t in cuts: continue
        v.append(np.abs(maps[t] - maps[t - 1]).mean())
    return float(np.mean(v))

def cut_recovery_lag(sals, cut_idx, tau=0.25, top=0.2, max_lag=30):
    prev = binarize(sals[cut_idx - 1], top)
    def iou(t):
        c = binarize(sals[t], top)
        return (c & prev).sum() / ((c | prev).sum() + 1e-8)
    n = min(max_lag, len(sals) - cut_idx)
    for k in range(n - 2):
        if all(iou(cut_idx + k + j) < tau for j in range(3)): return k
    return max_lag

def crop_recovery_lag(xs, target_xs, cut_idx, tol=0.05, need=3, max_lag=30):
    xs, target_xs = np.asarray(xs), np.asarray(target_xs)
    n = min(max_lag, len(xs) - cut_idx)
    for k in range(n - need + 1):
        if all(abs(xs[cut_idx + k + j] - target_xs[cut_idx + k + j]) < tol for j in range(need)):
            return k
    return max_lag

def crop_jitter(xs, cuts):
    xs, cuts = np.asarray(xs), set(cuts); acc, dist = [], []
    for t in range(1, len(xs) - 1):
        if t in cuts or (t + 1) in cuts: continue
        acc.append(abs(xs[t + 1] - 2 * xs[t] + xs[t - 1]))
        dist.append(abs(xs[t + 1] - xs[t]))
    return float(np.mean(acc)), float(np.sum(dist))
