import sys
import os
import torch
import torch.nn as nn

from models.smartframe import SmartFrame


class StepWrapper(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, h, gate):
        s, _, h2 = self.m.step(x, h, gate)
        return torch.sigmoid(s), h2


m = SmartFrame(pretrained=False)

if len(sys.argv) > 1:
    m.load_state_dict(
        torch.load(sys.argv[1], map_location="cpu")
    )

m.eval()
w = StepWrapper(m).eval()

sample = (
    torch.rand(1, 3, 224, 384),
    torch.zeros(1, 48, 7, 12),
    torch.zeros(1)
)

import ai_edge_torch

edge = ai_edge_torch.convert(w, sample)
edge.export("smartframe_fp32.tflite")

print(
    "Saved smartframe_fp32.tflite, size MB:",
    round(os.path.getsize("smartframe_fp32.tflite") / 1e6, 2)
)