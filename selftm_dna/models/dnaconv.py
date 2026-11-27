"""CNN khử nhiễu MDLM của DRAKES (drakes_dna/models/dnaconv.py) viết lại THUẦN torch; σ = 0 vì
   time_conditioning=False. Đã kiểm ở v30: khớp tuyệt đối với mã gốc DRAKES trên trọng số thật.
   Trọng số: dataloader_gosai.py (khoá drk_cnn_*). Lớp bọc giao diện net(c, x) (DPolicy) ở finetune_selftm.py."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _Fourier(nn.Module):
    def __init__(s, d, scale=30.0):
        super().__init__()
        s.W = nn.Parameter(torch.randn(d // 2) * scale, requires_grad=False)

    def forward(s, t):
        p = t[:, None] * s.W[None, :] * 2 * np.pi
        return torch.cat([torch.sin(p), torch.cos(p)], -1)


class _Dense(nn.Module):
    def __init__(s, i, o):
        super().__init__()
        s.dense = nn.Linear(i, o)

    def forward(s, x):
        return s.dense(x)


class DNACNN(nn.Module):
    """CNN khử nhiễu của DRAKES: token [B,L] ∈ {0..3 = ACGT, 4 = MASK} -> logit [B,L,5]."""

    def __init__(s, H=128, stacks=4, V=5):
        super().__init__()
        s.V = V
        s.linear = nn.Conv1d(V, H, 9, padding=4)
        s.time_embedder = nn.Sequential(_Fourier(H), nn.Linear(H, H))
        base = [(1, 4), (1, 4), (4, 16), (16, 64), (64, 256)]
        s.convs = nn.ModuleList([nn.Conv1d(H, H, 9, dilation=d, padding=p) for (d, p) in base for _ in range(stacks)])
        s.time_layers = nn.ModuleList([_Dense(H, H) for _ in range(5 * stacks)])
        s.norms = nn.ModuleList([nn.LayerNorm(H) for _ in range(5 * stacks)])
        s.final_conv = nn.Sequential(nn.Conv1d(H, H, 1), nn.ReLU(), nn.Conv1d(H, V, 1))

    def forward(s, x):
        te = F.relu(s.time_embedder(torch.zeros(x.shape[0], device=x.device)))
        feat = F.relu(s.linear(F.one_hot(x, s.V).to(te.dtype).permute(0, 2, 1)))
        for i in range(len(s.convs)):
            h = feat + s.time_layers[i](te)[:, :, None]
            h = s.norms[i](h.permute(0, 2, 1))
            h = F.relu(s.convs[i](h.permute(0, 2, 1)))
            feat = h + feat
        return s.final_conv(feat).permute(0, 2, 1)
