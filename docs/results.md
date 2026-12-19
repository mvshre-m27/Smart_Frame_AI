## Results (synthetic multi-shot set, 10 videos)

| method        |   CRL_crop |   CRL_map |   jitter_acc |   path_len |   flicker |
|:--------------|-----------:|----------:|-------------:|-----------:|----------:|
| EMA cut-gated |        0   |      7.5  |        0.001 |      0.315 |     0.002 |
| EMA no gate   |       13.4 |     21.25 |        0.001 |      0.624 |     0.002 |

Cut detector (threshold 0.5): precision=1.00, recall=1.00 (tp=16, fp=0, fn=0)

Notes: lower CRL / jitter / flicker is better. Flicker is a frame-difference proxy, not flow-warped. Scenes are procedurally generated; real-footage evaluation is future work.
