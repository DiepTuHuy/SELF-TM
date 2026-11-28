"""Trực quan hoá DỰ ĐOÁN TRÊN MỘT MẪU của benchmark DNA — 1 hình: dna_mau.png

   Một mẫu = MỘT chuỗi DNA 200 nt. Oracle ATAC (có sẵn trong repo) dự đoán xác suất chuỗi đó "mở" (cho phép gắn yếu tố phiên mã)
   ở 7 dòng tế bào; bài toán muốn chuỗi mở ở HepG2.
     A  Bốn chuỗi: DNA thật hoạt tính HepG2 cao nhất, chuỗi do mô hình gốc, DRAKES và SELF-TM sinh (mỗi ô = một nucleotide)
     B  Xác suất mở dự đoán của bốn chuỗi đó ở 7 dòng tế bào (HepG2 là dòng cần mở)
     C  Cả 32 chuỗi mỗi mô hình: bao nhiêu % chuỗi được dự đoán mở ở HepG2 (thước đo ATAC-Acc)
     D  Cả 32 chuỗi mỗi mô hình: phổ 3-mer giống nhóm DNA thật top 0,1% đến đâu (thước đo 3-mer, tối đa 1)

   QUY TẮC CHỌN MẪU (chốt trước khi chạy): chuỗi thật = chuỗi có hoạt tính HepG2 cao nhất trong 735 156 chuỗi; chuỗi sinh ra =
   chuỗi số 0 của mỗi mô hình (bộ lấy mẫu MDLM 128 bước của DRAKES, seed 0, 32 chuỗi/mô hình). Không chọn mẫu đẹp.
   SELF-TM: file mẫu đã lưu của cấu hình có J_low cao nhất ở λ = 0,05 trên seed 0–1 (cùng cấu hình dòng "SELF-TM λ=0,05" của
   dna_tatca.png), seed 0: results/samples/*.npy, 640 chuỗi sinh bằng bộ lấy mẫu MDLM của DRAKES. Chuỗi số 0 và 32 chuỗi đầu của file
   được dùng (chọn trước, không chọn mẫu đẹp). Mẫu này đã kiểm khớp results.csv (ATAC-Acc 83,6% cả hai).
   LƯU Ý: Oracle HepG2 (reward, 2,76 GB) không
   đi kèm repo nên hình dùng oracle ATAC; số "Pred-Activity" xem hình dna_tatca.png.
   Chạy:  python selftm_dna/visualize_sample.py [--data-dir DIR] [--out DIR] [--n 32] [--seed 0]   (CPU đủ, vài phút)"""
import os, sys, argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import dataloader_gosai as dl
from models.dnaconv import DNACNN
from oracle import EnformerOracle

D_L, MDLM_STEPS = 200, 128
MODELS = [("cnn_pre", "Mô hình gốc", "#8a8984"), ("cnn_drakes", "DRAKES", "#eb6834")]     # sinh mẫu bằng trọng số công bố của DRAKES
SELFTM = ("selftm", "SELF-TM", "#2a78d6")        # đọc từ file mẫu đã lưu (bộ lấy mẫu MDLM của DRAKES), không sinh lại
SELFTM_FILE = os.path.join(_HERE, "results", "samples", "D_l0.05_S2_a.1129_lr3.3e-4_b8_e.3518_t.5096_n2_s0.npy")
REAL = ("DNA thật", "#0b0b0b")
NT = {0: "#1baf7a", 1: "#2a78d6", 2: "#e0a21b", 3: "#eb6834"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def style():
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 12.5,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 10.5,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 10, "ytick.labelsize": 10.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "text.color": INK,
        "font.family": "DejaVu Sans"})


@torch.no_grad()
def mdlm_sample(net, n, steps=MDLM_STEPS, eps=1e-5):
    """Bộ lấy mẫu 'ddpm' của DRAKES/MDLM (sao chép từ finetune_selftm.mdlm_sample): lịch loglinear, bước cuối argmax vị trí còn che."""
    x = torch.full((n, D_L), 4, dtype=torch.long)
    ts = torch.linspace(1, eps, steps + 1)
    dt = (1 - eps) / steps
    for i in range(steps):
        t = float(ts[i])
        mt, ms = (1 - 1e-3) * t, (1 - 1e-3) * (t - dt)
        p = F.softmax(net(x)[..., :4], -1) * (mt - ms)
        q = torch.cat([p, torch.full((n, D_L, 1), ms)], -1)
        gn = 1e-10 - (torch.rand_like(q) + 1e-10).log()
        x = torch.where(x != 4, x, (q / gn).argmax(-1))
    return torch.where(x != 4, x, net(x)[..., :4].argmax(-1))


def tok(seq):
    lut = {c: i for i, c in enumerate("ACGT")}
    return torch.tensor([lut[c] for c in seq], dtype=torch.long)


@torch.no_grad()
def atac(orc, x, bs=16):
    return torch.cat([orc(F.one_hot(x[i:i + bs], 4).float().transpose(1, 2)) for i in range(0, x.shape[0], bs)])


def kmer3(x, top3):
    idx = (x[:, :-2] * 16 + x[:, 1:-1] * 4 + x[:, 2:]).reshape(-1)
    c = torch.bincount(idx, minlength=64).double()
    a, b = c - c.mean(), top3 - top3.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp(min=1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=dl.DEFAULT_DATA_DIR)
    ap.add_argument("--out", default=os.path.join(_HERE, "figures"))
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    o = dl.load("orc_atac", a.data_dir)
    orc = EnformerOracle(o["n_tasks"], o["n_tr"], act="sigmoid")
    orc.load_state_dict(o["sd"], strict=True)
    orc.requires_grad_(False)
    orc.eval()
    cells = [("SK-N-SH" if t == "SKNSH" else t) for t in o["tasks"]]
    hep = o["tasks"].index("HepG2")
    top3 = dl.load("stats", a.data_dir)["top3"].double()

    rel = os.path.join("mdlm", "gosai_data", "processed_data", "gosai_all.csv")
    pth = [p for d in (a.data_dir, dl.REPO_DATA) for p in (os.path.join(d, rel), os.path.join(d, rel + ".gz")) if os.path.exists(p)][0]
    df = pd.read_csv(pth, usecols=["seq", "hepg2"])
    k = int(df.hepg2.to_numpy().argmax())
    real_seq, real_act = df.seq.iloc[k], float(df.hepg2.iloc[k])
    real = tok(real_seq)[None]

    res = {}
    xs = torch.tensor(np.load(SELFTM_FILE).astype(np.int64))
    res[SELFTM[0]] = dict(x=xs[:a.n])
    for key, lab, col in MODELS:
        net = DNACNN()
        net.load_state_dict(dl.load(key, a.data_dir)["sd"], strict=True)
        net.eval()
        torch.manual_seed(a.seed)
        x = mdlm_sample(net, a.n)
        p = atac(orc, x)
        res[key] = dict(x=x, p=p, acc=100 * float((p[:, hep] > 0.5).float().mean()), k3=kmer3(x, top3))
        print(f"{lab:12s} % mở ở HepG2 {res[key]['acc']:.0f} | 3-mer {res[key]['k3']:.3f} | "
              f"chuỗi số 0: P(mở ở HepG2) = {float(p[0, hep]):.2f}")
    ps = atac(orc, res[SELFTM[0]]["x"])
    res[SELFTM[0]].update(p=ps, acc=100 * float((ps[:, hep] > 0.5).float().mean()), k3=kmer3(res[SELFTM[0]]["x"], top3))
    pall = atac(orc, xs)
    acc_all = f"{100 * float((pall[:, hep] > 0.5).float().mean()):.1f}".replace(".", ",")
    print(f"SELF-TM      % mở ở HepG2 {res[SELFTM[0]]['acc']:.0f} (32 chuỗi đầu), {100 * float((pall[:, hep] > 0.5).float().mean()):.1f} "
          f"(cả {len(xs)} chuỗi) | 3-mer {res[SELFTM[0]]['k3']:.3f} | chuỗi số 0: P(mở ở HepG2) = {float(ps[0, hep]):.2f}")
    p_real = atac(orc, real)
    ALL = MODELS + [SELFTM]
    print(f"DNA thật (hoạt tính {real_act:.2f}): P(mở ở HepG2) = {float(p_real[0, hep]):.2f}")

    style()
    fig = plt.figure(figsize=(12.5, 10.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.7, 1.3, 1.05], hspace=0.45, wspace=0.2)
    fig.suptitle("Một mẫu: chuỗi DNA 200 nt — oracle dự đoán chuỗi có \"mở\" ở tế bào gan (HepG2) hay không",
                 x=0.06, ha="left", fontsize=14, fontweight="bold")

    # A. ba chuỗi
    ax = fig.add_subplot(gs[0, :])
    rows = [(f"{REAL[0]}\nhoạt tính {real_act:.1f}".replace(".", ","), real[0])] + \
           [(lab, res[key]["x"][0]) for key, lab, _ in ALL]
    for r, (lab, s) in enumerate(rows):
        ax.imshow(np.array([[matplotlib.colors.to_rgb(NT[int(i)]) for i in s]]), extent=(0, D_L, -r, -r + 0.82), aspect="auto")
        ax.text(-3, -r + 0.41, lab, ha="right", va="center", fontsize=10.5, fontweight="bold")
    ax.set_xlim(0, D_L)
    ax.set_ylim(-len(rows) + 0.9, 1.0)
    ax.axis("off")
    ax.set_title("A  Bốn chuỗi (mỗi vạch = một nucleotide)", loc="left", pad=6)
    for i, (c, ch) in enumerate(zip(NT.values(), "ACGT")):
        ax.add_patch(plt.Rectangle((D_L - 62 + i * 16, 0.99), 4, 0.35, color=c, clip_on=False))
        ax.text(D_L - 62 + i * 16 + 5.5, 1.16, ch, fontsize=10, va="center", clip_on=False)

    # B. xác suất mở ở 7 dòng tế bào
    ax = fig.add_subplot(gs[1, :])
    series = [(REAL[0], REAL[1], p_real[0].numpy())] + [(lab, col, res[key]["p"][0].numpy()) for key, lab, col in ALL]
    x = np.arange(len(cells))
    w = 0.2
    for i, (lab, col, v) in enumerate(series):
        bars = ax.bar(x + (i - 1.5) * w, 100 * v, w * 0.92, color=col, label=lab)
        for r, val in zip(bars, v):
            if True:
                ax.text(r.get_x() + r.get_width() / 2, 100 * val + 1.5, f"{100 * val:.0f}", ha="center", fontsize=8)
    ax.axhline(50, color=INK, lw=1, ls="--", label="ngưỡng \"mở\" (50%)")
    ax.axvspan(hep - 0.5, hep + 0.5, color="#2a78d6", alpha=0.08, lw=0, zorder=0)
    ax.set_xticks(x, cells)
    ax.get_xticklabels()[hep].set_fontweight("bold")
    ax.set_ylim(0, 118)
    ax.set_title("B  Xác suất chuỗi mở ở từng dòng tế bào (vùng xanh = HepG2, dòng cần mở)")
    ax.set_ylabel("xác suất mở dự đoán (%)")
    ax.legend(frameon=False, fontsize=10, loc="upper left", ncol=5)
    ax.grid(axis="x", visible=False)

    # C, D. cả n chuỗi mỗi mô hình
    for j, (ttl, fn, fmt, ylab, ymax) in enumerate([
            (f"C  % chuỗi dự đoán mở ở HepG2 (trong {a.n})", lambda r: r["acc"], "{:.0f}%", "%", 108),
            (f"D  Giống DNA thật top 0,1% (3-mer, tối đa 1)", lambda r: r["k3"], "{:.2f}", "tương quan", 1.12)]):
        ax = fig.add_subplot(gs[2, j])
        vals = [fn(res[key]) for key, _, _ in ALL]
        bars = ax.bar([lab for _, lab, _ in ALL], vals, color=[c for _, _, c in ALL], width=0.6)
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + ymax * 0.015, fmt.format(v).replace(".", ","), ha="center",
                    fontsize=12, fontweight="bold")
        ax.set_ylim(0, ymax)
        ax.set_title(ttl)
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)

    fig.text(0.06, 0.006, "SELF-TM: cấu hình J_low cao nhất ở λ = 0,05 (seed 0). Chuỗi thật = hoạt tính HepG2 cao nhất trong dữ liệu;\n"
             f"chuỗi sinh ra = chuỗi số 0 của mỗi mô hình ({a.n} chuỗi/mô hình; SELF-TM trên cả {len(xs)} chuỗi: {acc_all}% mở ở HepG2); chọn trước, không chọn mẫu đẹp.", fontsize=9.5, color=INK2, va="bottom")
    fig.subplots_adjust(left=0.13, right=0.97, top=0.93, bottom=0.085)
    out = os.path.join(a.out, "dna_mau.png")
    fig.savefig(out, dpi=170)
    print("đã ghi", out)


if __name__ == "__main__":
    main()
