import torch
import torch.nn as nn
import os

from models.smartframe import SmartFrame


class StepWrapper(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, h, gate):
        s, _, h2 = self.m.step(x, h, gate)
        return torch.sigmoid(s), h2


w = StepWrapper(
    SmartFrame(pretrained=False).eval()
).eval()

sample = (
    torch.rand(1, 3, 224, 384),
    torch.zeros(1, 48, 7, 12),
    torch.zeros(1)
)

torch.onnx.export(
    w,
    sample,
    "smartframe.onnx",
    opset_version=17,
    input_names=["frame", "state_in", "gate"],
    output_names=["saliency", "state_out"],
    dynamo=False
)

print(
    "Saved smartframe.onnx, size MB:",
    round(os.path.getsize("smartframe.onnx") / 1e6, 2)
)