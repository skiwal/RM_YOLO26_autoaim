"""ArmorNet - task-specific lightweight armor-plate keypoint detector for RoboMaster.

Design (deliberately NOT a generic YOLO):
  * Input 320x320 letterbox.
  * Tiny depthwise-separable CNN from scratch (no ImageNet pretrained weights).
  * CenterNet-style anchor-free, NMS-free center heatmap head.
  * One cell predicts: center heatmap logit (1) + sub-cell offset (2) +
    box size (2, log units of stride) + 4 corner offsets from center (8) +
    faction logits (3) + type logits (9).

Output at stride 8 => 40x40 grid for 320 input.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_FACTIONS = 3  # 0=blue 1=red 2=other
NUM_TYPES = 9      # G,1,2,3,4,5,O,Bs,Bb
NUM_HEAD = 1 + 2 + 2 + 8 + NUM_FACTIONS + NUM_TYPES  # 25


class ConvBNAct(nn.Sequential):
    def __init__(self, c1, c2, k=3, s=1, g=1, act=True):
        layers = [nn.Conv2d(c1, c2, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(c2)]
        if act:
            layers.append(nn.SiLU(inplace=True))
        super().__init__(*layers)


class DSBlock(nn.Module):
    """Depthwise-separable conv block with optional residual."""

    def __init__(self, c1, c2, s=1):
        super().__init__()
        self.dw = ConvBNAct(c1, c1, 3, s, g=c1)
        self.pw = ConvBNAct(c1, c2, 1, 1)
        self.res = c1 == c2 and s == 1

    def forward(self, x):
        y = self.pw(self.dw(x))
        return x + y if self.res else y


class ArmorNet(nn.Module):
    def __init__(self, width=1.0, num_factions=NUM_FACTIONS, num_types=NUM_TYPES):
        super().__init__()
        c = [int(round(x * width)) for x in (16, 32, 64, 96, 128)]
        self.width = width
        self.num_factions = num_factions
        self.num_types = num_types

        self.stem = ConvBNAct(3, c[0], 3, 2)                                    # /2 160
        self.s1 = nn.Sequential(DSBlock(c[0], c[1], 2), DSBlock(c[1], c[1], 1))  # /4 80
        self.s2 = nn.Sequential(DSBlock(c[1], c[2], 2), DSBlock(c[2], c[2], 1))  # /8 40
        self.s3 = nn.Sequential(DSBlock(c[2], c[3], 2), DSBlock(c[3], c[3], 1))  # /16 20
        self.s4 = nn.Sequential(DSBlock(c[3], c[4], 2), DSBlock(c[4], c[4], 1))  # /32 10

        # light FPN: top-down to stride 8 (P3 = 40x40 for 320 input)
        self.lat4 = ConvBNAct(c[4], 64, 1, 1)
        self.lat3 = ConvBNAct(c[3], 64, 1, 1)
        self.lat2 = ConvBNAct(c[2], 64, 1, 1)
        self.f3 = DSBlock(64, 64, 1)
        self.f2 = DSBlock(64, 64, 1)

        self.head = nn.Sequential(ConvBNAct(64, 64, 3), nn.Conv2d(64, NUM_HEAD, 1))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # heatmap bias: start from low prior probability (focal loss stability)
        with torch.no_grad():
            self.head[-1].bias[0] = -2.19

    def forward(self, x):
        x = self.stem(x)
        x = self.s1(x)
        p2 = self.s2(x)      # /8
        p3 = self.s3(p2)     # /16
        p4 = self.s4(p3)     # /32
        q4 = self.lat4(p4)
        q3 = self.f3(self.lat3(p3) + F.interpolate(q4, scale_factor=2, mode="nearest"))
        q2 = self.f2(self.lat2(p2) + F.interpolate(q3, scale_factor=2, mode="nearest"))
        o = self.head(q2)
        hm = o[:, 0:1]
        off = o[:, 1:3]
        wh = o[:, 3:5]
        kpt = o[:, 5:13]
        fac = o[:, 13:13 + self.num_factions]
        typ = o[:, 13 + self.num_factions:13 + self.num_factions + self.num_types]
        return {"hm": hm, "off": off, "wh": wh, "kpt": kpt, "faction": fac, "type": typ}


def decode_armornet(out, stride=8, topk=100, conf_thr=0.01):
    """Decode ArmorNet output dict (B,C,H,W) -> list of per-image dicts.

    Returns dict of tensors per image: boxes xyxy (in input px), kpts (N,4,2),
    conf (N,), cls (N, 36-class index = faction*9+type), faction, type.
    """
    hm = torch.sigmoid(out["hm"])           # B,1,H,W
    B, _, H, W = hm.shape
    hmax = F.max_pool2d(hm, 3, 1, 1)
    peaks = (hm == hmax) & (hm > conf_thr)
    scores = hm.flatten(2)                   # B,1,HW
    # top-k per image over peaks only (set non-peaks to -1)
    pflat = torch.where(peaks.flatten(2), scores, torch.zeros_like(scores) - 1.0)
    k = min(topk, H * W)
    topv, topi = pflat.topk(k, dim=2)        # B,1,k
    results = []
    for b in range(B):
        v = topv[b, 0]
        keep = v > 0
        if keep.sum() == 0:
            results.append({"boxes": torch.zeros(0, 4), "kpts": torch.zeros(0, 4, 2),
                            "conf": torch.zeros(0), "cls": torch.zeros(0, dtype=torch.long),
                            "faction": torch.zeros(0, dtype=torch.long), "type": torch.zeros(0, dtype=torch.long)})
            continue
        ind = topi[b, 0][keep]
        v = v[keep]
        iy = ind // W
        ix = ind % W
        off = out["off"][b].flatten(1)[:, ind]        # 2,k
        wh = out["wh"][b].flatten(1)[:, ind]          # 2,k
        kp = out["kpt"][b].flatten(1)[:, ind].t()     # k,8
        fac = out["faction"][b].flatten(1)[:, ind].t()  # k,4
        typ = out["type"][b].flatten(1)[:, ind].t()     # k,9

        cx = (ix.float() + off[0]) * stride
        cy = (iy.float() + off[1]) * stride
        w = torch.exp(wh[0].clamp(-4, 4)) * stride
        h = torch.exp(wh[1].clamp(-4, 4)) * stride
        # corners: centre + offsets (stride units) -> 4 pairs
        kpts = (kp.reshape(-1, 4, 2) * stride + torch.stack([cx, cy], -1)[:, None, :])
        fprob = fac.softmax(-1).max(-1).values
        tprob = typ.softmax(-1).max(-1).values
        conf = v * fprob * tprob
        cls = fac.argmax(-1) * NUM_TYPES + typ.argmax(-1)
        results.append({
            "boxes": torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1),
            "kpts": kpts, "conf": conf, "cls": cls,
            "faction": fac.argmax(-1), "type": typ.argmax(-1),
        })
    return results
