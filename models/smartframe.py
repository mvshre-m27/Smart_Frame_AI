import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class ConvGRUCell(nn.Module):
    def __init__(self, c_in, c_hid, k=3):
        super().__init__()
        p = k // 2
        self.gates = nn.Conv2d(
            c_in + c_hid, 2 * c_hid, k, padding=p
        )
        self.cand = nn.Conv2d(
            c_in + c_hid, c_hid, k, padding=p
        )
        self.c_hid = c_hid

    def forward(self, x, h=None):
        if h is None:
            h = x.new_zeros(
                x.size(0), self.c_hid, x.size(2), x.size(3)
            )
        z, r = torch.sigmoid(
            self.gates(torch.cat([x, h], 1))
        ).chunk(2, 1)
        n = torch.tanh(
            self.cand(torch.cat([x, r * h], 1))
        )
        return (1 - z) * h + z * n


def cbr(i, o, k=3):
    return nn.Sequential(
        nn.Conv2d(i, o, k, padding=k // 2, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True)
    )


class SmartFrame(nn.Module):
    """Single-frame streaming saliency model."""

    def __init__(self, ch=48, pretrained=True):
        super().__init__()

        self.enc = timm.create_model(
            'mobilenetv3_small_100',
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4)
        )

        chs = self.enc.feature_info.channels()

        self.lat = nn.ModuleList([
            nn.Conv2d(c, ch, 1) for c in chs
        ])

        self.gru = ConvGRUCell(ch, ch)

        self.smooth = nn.ModuleList([
            cbr(ch, ch) for _ in chs[:-1]
        ])

        self.sal_head = nn.Sequential(
            cbr(ch, ch // 2),
            nn.Conv2d(ch // 2, 1, 1)
        )

        self.edge_head = nn.Sequential(
            cbr(ch, ch // 2),
            nn.Conv2d(ch // 2, 1, 1)
        )

        self.register_buffer(
            'mean',
            torch.tensor([0.485, 0.456, 0.406])
            .view(1, 3, 1, 1)
        )

        self.register_buffer(
            'std',
            torch.tensor([0.229, 0.224, 0.225])
            .view(1, 3, 1, 1)
        )

        self.ch = ch

    def step(self, x, h=None, gate=None):
        H, W = x.shape[-2:]
        feats = self.enc((x - self.mean) / self.std)
        l = [m(f) for m, f in zip(self.lat, feats)]

        if h is not None and gate is not None:
            h = h * (1 - gate).view(-1, 1, 1, 1)

        h = self.gru(l[-1], h)
        p = h

        for i in range(len(l) - 2, -1, -1):
            p = F.interpolate(
                p,
                size=l[i].shape[-2:],
                mode='bilinear',
                align_corners=False
            ) + l[i]
            p = self.smooth[i](p)

        def up(t):
            return F.interpolate(
                t,
                size=(H, W),
                mode='bilinear',
                align_corners=False
            )

        return up(self.sal_head(p)), up(self.edge_head(p)), h


if __name__ == "__main__":
    m = SmartFrame(pretrained=False).eval()

    n = sum(p.numel() for p in m.parameters())
    print(f"params: {n / 1e6:.3f} M")

    x = torch.rand(1, 3, 224, 384)

    with torch.no_grad():
        s, e, h = m.step(x)
        print("saliency:", tuple(s.shape),
              "| state:", tuple(h.shape))

        s1, _, h1 = m.step(x, h, torch.zeros(1))
        s2, _, h2 = m.step(x, h, torch.ones(1))
        s3, _, h3 = m.step(x, None, None)

        print("gate=1 equals fresh start:",
              torch.allclose(s2, s3, atol=1e-5))

        print("gate=0 differs from fresh start:",
              not torch.allclose(s1, s3, atol=1e-5))