"""Oracle gReLU EnformerPretrainedModel viết lại THUẦN torch: reward 'ft' / 'eval' (hồi quy 3 tác vụ) và ATAC
   (nhị phân 7 dòng tế bào). Đã kiểm ở v30: khớp tuyệt đối với mã gốc gReLU trên trọng số thật.
   Trọng số: dataloader_gosai.py (khoá drk_orc_*). Nạp + chấm điểm: DProblem trong finetune_selftm.py."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _L(nn.Module):              # bọc để khớp tên khoá 'xxx.layer.*' của gReLU
    def __init__(s, layer):
        super().__init__()
        s.layer = layer

    def forward(s, x):
        return s.layer(x)


def _gelu_e(x):
    return torch.sigmoid(1.702 * x) * x


class _AttnPool(nn.Module):
    def __init__(s, dim, p=2):
        super().__init__()
        s.p = p
        s.to_attn_logits = nn.Conv2d(dim, dim, 1, bias=False)

    def forward(s, x):
        b, d, n = x.shape
        r = n % s.p
        if r:
            x = F.pad(x, (0, r))
            mask = F.pad(torch.zeros(b, 1, n, dtype=torch.bool, device=x.device), (0, r), value=True)
        x = x.reshape(b, d, -1, s.p)
        lg = s.to_attn_logits(x)
        if r:
            lg = lg.masked_fill(mask.reshape(b, 1, -1, s.p), -torch.finfo(lg.dtype).max)
        return (x * lg.softmax(-1)).sum(-1)


class _CB(nn.Module):
    """gReLU ConvBlock thứ tự NACDR: BN(vào) -> GELU -> Conv -> (+ dư) -> (attn pool 2)."""

    def __init__(s, cin, cout, k, residual=False, pool=False):
        super().__init__()
        s.norm = _L(nn.BatchNorm1d(cin))
        s.conv = nn.Conv1d(cin, cout, k, padding="same")
        s.residual = residual
        s.pool = _L(_AttnPool(cout)) if pool else None

    def forward(s, x):
        h = s.conv(_gelu_e(s.norm(x)))
        if s.residual:
            h = h + x
        return s.pool(h) if s.pool is not None else h


def _pos_embed(n, feat, device, dtype):
    dist = torch.arange(-n + 1, n, device=device)
    nb = feat // 6
    a = dist.abs()[..., None]
    hl = (2 ** torch.linspace(3.0, math.log(n) / math.log(2.0), nb, device=device))[None, :]
    e1 = torch.exp(-math.log(2.0) / hl * a)
    cw = 2 ** torch.arange(1, nb + 1, device=device).to(dtype) - 1
    e2 = (cw[None, :] > a).to(dtype)
    sd, sm = n / (2 * nb), n / nb
    mean = torch.linspace(sm, n, nb, device=device)[None, :]
    conc, rate = (mean / sd) ** 2, mean / sd ** 2
    xx = dist.to(dtype).abs()[..., None]
    pr = torch.exp(torch.xlogy(conc - 1.0, xx) - rate * xx - (torch.lgamma(conc) - conc * torch.log(rate))) + 1e-8
    e3 = pr / torch.amax(pr, -1, keepdim=True)
    e = torch.cat([e1, e2, e3], -1)
    return torch.cat([e, torch.sign(dist)[..., None] * e], -1).to(dtype)


def _rel_shift(x):
    x = torch.cat([torch.zeros_like(x[..., :1]), x], -1)
    _, h, t1, t2 = x.shape
    x = x.reshape(-1, h, t2, t1)[:, :, 1:, :].reshape(-1, h, t1, t2 - 1)
    return x[..., :((t2 + 1) // 2)]


class _MHA(nn.Module):
    def __init__(s, dim, heads=8, dk=64):
        super().__init__()
        dv = dim // heads
        s.h, s.scale, s.nrel = heads, dk ** -0.5, dim // heads
        s.to_q = nn.Linear(dim, dk * heads, bias=False)
        s.to_k = nn.Linear(dim, dk * heads, bias=False)
        s.to_v = nn.Linear(dim, dv * heads, bias=False)
        s.to_out = nn.Linear(dv * heads, dim)
        s.to_rel_k = nn.Linear(s.nrel, dk * heads, bias=False)
        s.rel_content_bias = nn.Parameter(torch.zeros(1, heads, 1, dk))
        s.rel_pos_bias = nn.Parameter(torch.zeros(1, heads, 1, dk))

    def forward(s, x):
        b, n, _ = x.shape
        sp = lambda t: t.reshape(b, n, s.h, -1).transpose(1, 2)
        q, k, v = sp(s.to_q(x)) * s.scale, sp(s.to_k(x)), sp(s.to_v(x))
        content = torch.einsum("bhid,bhjd->bhij", q + s.rel_content_bias, k)
        rk = s.to_rel_k(_pos_embed(n, s.nrel, x.device, s.to_rel_k.weight.dtype))
        rk = rk.reshape(rk.shape[0], s.h, -1).transpose(0, 1)
        rel = _rel_shift(torch.einsum("bhid,hjd->bhij", q + s.rel_pos_bias, rk))
        out = torch.einsum("bhij,bhjd->bhid", (content + rel).softmax(-1), v)
        return s.to_out(out.transpose(1, 2).reshape(b, n, -1))


class _Lin(nn.Module):
    def __init__(s, i, o, norm):
        super().__init__()
        if norm:
            s.norm = _L(nn.LayerNorm(i))
        s.linear = nn.Linear(i, o)

    def forward(s, x):
        return s.linear(s.norm(x) if hasattr(s, "norm") else x)


class _FFN(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.dense1, s.dense2 = _Lin(d, 2 * d, True), _Lin(2 * d, d, False)

    def forward(s, x):
        return s.dense2(F.relu(s.dense1(x)))


class _TB(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.norm, s.mha, s.ffn = _L(nn.LayerNorm(d)), _MHA(d), _FFN(d)

    def forward(s, x):
        x = x + s.mha(s.norm(x))
        return x + s.ffn(x)


class _Seq(nn.Module):
    def __init__(s, *m):
        super().__init__()
        for i, mm in enumerate(m):
            s.add_module(str(i), mm)

    def forward(s, x):
        for mm in s.children():
            x = mm(x)
        return x


class EnformerOracle(nn.Module):
    """gReLU EnformerPretrainedModel(n_tasks, n_transformers) ở chế độ eval — vào one-hot [B,4,L], ra [B,n_tasks]."""

    def __init__(s, n_tasks, n_transformers=11, C=1536, act=None):
        super().__init__()
        half = C // 2
        base = math.exp(math.log(C / half) / 5)
        f = [half] + [int(round(half * base ** i / 128) * 128) for i in range(6)]
        blocks = [_Seq(nn.Conv1d(4, half, 15, padding="same"), _CB(half, half, 1, True, True))]
        blocks += [_Seq(_CB(f[i - 1], f[i], 5), _CB(f[i], f[i], 1, True, True)) for i in range(1, 7)]
        s.embedding = nn.Module()
        s.embedding.conv_tower = nn.Module()
        s.embedding.conv_tower.blocks = nn.ModuleList(blocks)
        s.embedding.transformer_tower = nn.Module()
        s.embedding.transformer_tower.blocks = nn.ModuleList([_TB(C) for _ in range(n_transformers)])
        s.embedding.pointwise_conv = _CB(C, 2 * C, 1)
        s.head = nn.Module()
        s.head.channel_transform = nn.Module()
        s.head.channel_transform.conv = _L(nn.Conv1d(2 * C, n_tasks, 1))
        s.act = act

    def forward(s, x):
        e = s.embedding
        for b in e.conv_tower.blocks:
            x = b(x)
        x = x.transpose(1, 2)
        for b in e.transformer_tower.blocks:
            x = b(x)
        x = _gelu_e(e.pointwise_conv(x.transpose(1, 2)))
        y = s.head.channel_transform.conv(x).mean(-1)
        return torch.sigmoid(y) if s.act == "sigmoid" else y
