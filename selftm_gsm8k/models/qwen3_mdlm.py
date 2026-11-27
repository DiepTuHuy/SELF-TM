"""Qwen3-0.6B A2D-MDLM (dLLM, masked diffusion LM) viết lại THUẦN torch để gắn LoRA và cắt đầu ra về từ vựng thu
   gọn V': attention HAI CHIỀU (chỉ che token đệm), không dịch logit, token che <|mask|>. Trọng số gốc (QBase) đóng
   băng và CHIA SẺ giữa π_old và π_θ; chỉ LoRA được huấn luyện (B = 0 lúc đầu -> π_θ = π_old đúng từng bit).
   Trọng số tải từ Hugging Face trong g_prepare() của finetune_selftm.py; lớp bọc net(c, x) (GPolicy) cũng ở đó."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

G_LORA_R, G_LORA_ALPHA = 16, 32            # LoRA r = 16, α = 32 trên q, k, v, o, gate, up, down
G_LORA_SCALE = G_LORA_ALPHA / G_LORA_R
G_T = ("q", "k", "v", "o", "gate", "up", "down")


def _gqa_ok():
    try:
        q = torch.zeros(1, 4, 2, 8)
        F.scaled_dot_product_attention(q, q[:, :2], q[:, :2], enable_gqa=True)
        return True
    except Exception:
        return False


_GQA = _gqa_ok()


def _rms(x, w, eps):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(x.dtype)


def _rot(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], -1)


class QLayer(nn.Module):
    def __init__(s, c):
        super().__init__()
        d, hd, nh, nk, ff = c["hidden_size"], c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"], \
            c["intermediate_size"]
        s.nh, s.nk, s.hd, s.eps = nh, nk, hd, float(c["rms_norm_eps"])
        s.lin = nn.ModuleDict(dict(q=nn.Linear(d, nh * hd, bias=False), k=nn.Linear(d, nk * hd, bias=False),
                                   v=nn.Linear(d, nk * hd, bias=False), o=nn.Linear(nh * hd, d, bias=False),
                                   gate=nn.Linear(d, ff, bias=False), up=nn.Linear(d, ff, bias=False),
                                   down=nn.Linear(ff, d, bias=False)))
        s.n1, s.n2 = nn.Parameter(torch.ones(d)), nn.Parameter(torch.ones(d))
        s.qn, s.kn = nn.Parameter(torch.ones(hd)), nn.Parameter(torch.ones(hd))

    def _lin(s, n, z, lo):
        y = s.lin[n](z)
        if lo is not None:
            y = y + F.linear(F.linear(z, lo[n][0].to(z.dtype)), lo[n][1].to(z.dtype)) * G_LORA_SCALE
        return y

    def forward(s, h, cos, sin, am, lo):
        B, L, _ = h.shape
        x = _rms(h, s.n1, s.eps)
        q = _rms(s._lin("q", x, lo).view(B, L, s.nh, s.hd), s.qn, s.eps).transpose(1, 2)
        k = _rms(s._lin("k", x, lo).view(B, L, s.nk, s.hd), s.kn, s.eps).transpose(1, 2)
        v = s._lin("v", x, lo).view(B, L, s.nk, s.hd).transpose(1, 2)
        co, si = cos.to(q.dtype), sin.to(q.dtype)
        q, k = q * co + _rot(q) * si, k * co + _rot(k) * si
        if s.nh != s.nk and _GQA:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=am, enable_gqa=True)
        else:
            if s.nh != s.nk:
                k, v = k.repeat_interleave(s.nh // s.nk, 1), v.repeat_interleave(s.nh // s.nk, 1)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=am)
        h = h + s._lin("o", a.transpose(1, 2).reshape(B, L, s.nh * s.hd), lo)
        x = _rms(h, s.n2, s.eps)
        return h + s._lin("down", F.silu(s._lin("gate", x, lo)) * s._lin("up", x, lo), lo)


class LoRA(nn.Module):
    """A: [r, d_in] (đều), B: [d_out, r] = 0. Thứ tự phẳng: lớp i, mục tiêu j -> chỉ số i*7 + j."""

    def __init__(s, dims, nl, r, dev):
        super().__init__()
        s.A, s.B = nn.ParameterList(), nn.ParameterList()
        for _ in range(nl):
            for n in G_T:
                din, dout = dims[n]
                bd = 1.0 / math.sqrt(din)
                s.A.append(nn.Parameter((torch.rand(r, din, device=dev) * 2 - 1) * bd))
                s.B.append(nn.Parameter(torch.zeros(dout, r, device=dev)))

    def layer(s, i):
        return {n: (s.A[i * 7 + j], s.B[i * 7 + j]) for j, n in enumerate(G_T)}


class QBase(nn.Module):
    """Qwen3 đóng băng: embedding, các lớp, norm cuối; đầu ra chỉ trên V' (head_w = hàng của V'); vmap: id thu gọn -> id
       đầy đủ (chỉ số A = token che). Không có tham số huấn luyện."""

    def __init__(s, c, vfull, mask_id, max_len):
        super().__init__()
        d, hd = c["hidden_size"], c["head_dim"]
        s.cfg, s.eps, s.nl = c, float(c["rms_norm_eps"]), c["num_hidden_layers"]
        s.emb = nn.Embedding(c["vocab_size"], d)
        s.layers = nn.ModuleList([QLayer(c) for _ in range(s.nl)])
        s.norm = nn.Parameter(torch.ones(d))
        s.register_buffer("head_w", torch.zeros(len(vfull), d))
        s.register_buffer("vmap", torch.cat([torch.as_tensor(vfull, dtype=torch.long), torch.tensor([mask_id])]))
        inv = 1.0 / (float(c["rope_theta"]) ** (torch.arange(0, hd, 2).float() / hd))
        fr = torch.outer(torch.arange(max_len).float(), inv)
        em = torch.cat([fr, fr], -1)
        s.register_buffer("cos", em.cos(), persistent=False)
        s.register_buffer("sin", em.sin(), persistent=False)
        s.requires_grad_(False)

    def cast(s, dt):
        """Ép tham số + head_w sang dt (giữ cos/sin ở fp32)."""
        for p in s.parameters():
            p.data = p.data.to(dt)
        s.head_w = s.head_w.to(dt)

    def hidden(s, ids, valid, lora, ck):
        h = s.emb(ids)
        L = ids.shape[1]
        cos, sin = s.cos[:L][None, None], s.sin[:L][None, None]
        am = valid[:, None, None, :]
        for i, ly in enumerate(s.layers):
            lo = None if lora is None else lora.layer(i)
            if ck:
                h = torch.utils.checkpoint.checkpoint(ly, h, cos, sin, am, lo, use_reentrant=False)
            else:
                h = ly(h, cos, sin, am, lo)
        return h

    def load(s, sd, vfull):
        """sd: state dict kiểu Qwen3ForCausalLM (khoá có hoặc không có tiền tố 'model.')."""
        sd = {(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}
        need = ["embed_tokens.weight", "norm.weight", "layers.0.self_attn.q_proj.weight", "layers.0.self_attn.q_norm.weight",
                f"layers.{s.nl - 1}.mlp.down_proj.weight"]
        miss = [k for k in need if k not in sd]
        if miss:
            raise RuntimeError(f"checkpoint thiếu khoá {miss}; có {len(sd)} khoá, ví dụ {sorted(sd)[:6]}")
        with torch.no_grad():
            s.emb.weight.copy_(sd["embed_tokens.weight"])
            s.norm.copy_(sd["norm.weight"])
            for i, ly in enumerate(s.layers):
                p = f"layers.{i}."
                for n, key in (("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"),
                               ("o", "self_attn.o_proj"), ("gate", "mlp.gate_proj"), ("up", "mlp.up_proj"),
                               ("down", "mlp.down_proj")):
                    ly.lin[n].weight.copy_(sd[p + key + ".weight"])
                ly.n1.copy_(sd[p + "input_layernorm.weight"]); ly.n2.copy_(sd[p + "post_attention_layernorm.weight"])
                ly.qn.copy_(sd[p + "self_attn.q_norm.weight"]); ly.kn.copy_(sd[p + "self_attn.k_norm.weight"])
            hw = sd["lm_head.weight"] if "lm_head.weight" in sd else sd["embed_tokens.weight"]
            s.head_w.copy_(hw[torch.as_tensor(vfull, dtype=torch.long)].to(s.head_w.dtype))
