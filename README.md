## Results

Synthetic evaluation (Person B, synthetic data, 10 videos): see [docs/results.md](docs/results.md) and [docs/leakage_plot.png](docs/leakage_plot.png).

Verbatim numbers from `docs/results.md` (synthetic data):

| method        |   CRL_crop |   CRL_map |   jitter_acc |   path_len |   flicker |
|:--------------|-----------:|----------:|-------------:|-----------:|----------:|
| EMA cut-gated |        0   |      7.5  |        0.001 |      0.315 |     0.002 |
| EMA no gate   |       13.4 |     21.25 |        0.001 |      0.624 |     0.002 |

Cut detector (threshold 0.5, synthetic data): precision=1.00, recall=1.00 (tp=16, fp=0, fn=0)

### Proof of concept (Person C — synthetic data, not real footage)

Generated from [crl_table.csv](crl_table.csv) using self-generated synthetic clips from `tools/make_synthetic_clips.py` (see [clips/SOURCES.md](clips/SOURCES.md)). All three pairs returned `MATCH` at the default threshold `--thr 0.5` (no non-default `--thr` needed).

| Pair | CRL no gate (frames) | CRL cut-gated (frames) |
|---|---:|---:|
| clip1.mp4+clip2.mp4 | 18 | 0 |
| clip3.mp4+clip4.mp4 | 17 | 0 |
| clip5.mp4+clip6.mp4 | 9 | 0 |

Plots: [leakage_plot_pair1.png](leakage_plot_pair1.png) (also copied to [leakage_plot.png](leakage_plot.png)), [leakage_plot_pair2.png](leakage_plot_pair2.png), [leakage_plot_pair3.png](leakage_plot_pair3.png).

CRL = cut recovery lag, frames after a cut until the crop centre matches the new shot. Lower is better.

Architecture (Person A): Parameters, .tflite size and phone latency: not measured yet (pending Person A).

Weights are NOT final. These are measurements of the architecture, not of a trained model.

Demo: demo.mp4 (left: no cut gate, right: cut-gated; synthetic data; generated on `clip1.mp4` + `clip2.mp4`) is shared via Drive (link: TODO). Stills: [docs/demo_frames/](docs/demo_frames/).

Limitations: short synthetic clips (real-footage evaluation is still pending), saliency-based crop is not perfect, histogram cut detector, flicker is a frame-difference proxy, RAM and energy not assessed, real-footage evaluation is future work.
