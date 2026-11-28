"""Trực quan hoá DỰ ĐOÁN TRÊN MỘT MẪU của benchmark protein — 1 hình: protein_mau.png

   Một mẫu = MỘT xương sống (backbone) của tập kiểm tra: mô hình nhận hình dạng 3D, thiết kế chuỗi acid amin; oracle ddG
   (bản 'eval', cùng bản báo cáo Pred-ddG của DRAKES) dự đoán độ bền của chuỗi thiết kế (ddG > 0 = bền hơn).
     A  Dự đoán độ bền (ddG) của 32 chuỗi thiết kế: mô hình gốc so với DRAKES; vạch = chuỗi tự nhiên của xương sống này
     B  Bối cảnh: cả 12 xương sống kiểm tra (ddG trung vị mỗi xương sống) — mẫu đang xem là cột có dấu ▼
     C  Một chuỗi cụ thể (chuỗi số 0): từng vị trí trùng (ô nhạt) hay khác (ô đậm) chuỗi tự nhiên
     D  Từng vị trí: bao nhiêu % trong 32 chuỗi giữ đúng acid amin tự nhiên

   QUY TẮC CHỌN MẪU (chốt trước khi chạy, không chọn mẫu đẹp): xương sống ĐẦU TIÊN của tập kiểm tra theo thứ tự trong băng
   dữ liệu; 32 chuỗi/mô hình bằng bộ lấy mẫu flow-matching 50 bước của DRAKES, seed 0.
   SELF-TM: file mẫu đã lưu của cấu hình có J_low cao nhất ở λ = 0,0125 (seed 0, đủ 96k lần gọi reward): results/samples/*.npy,
   1536 chuỗi = 12 xương sống kiểm tra × 128, sinh bằng bộ lấy mẫu flow-matching của DRAKES. Mỗi xương sống lấy 32 chuỗi đầu của
   khối 128. Đã kiểm khớp results.csv (Pred-ddG trung vị 1,5345 so với 1,5336; %(ddG>0) 83,3 cả hai).
   Chạy:  python selftm_protein/visualize_sample.py [--data-dir DIR] [--out DIR] [--n 32] [--seed 0]   (CPU đủ, ~1-2 phút)"""
import os, sys, argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import dataloader_proteindpo as dl
from fmif.model import FMIF
from protein_oracle.oracle import FOracle

F_MASK, F_K, F_KNN = 21, 80, 30
FM_STEPS, FM_MIN_T, FM_TEMP = 50, 1e-2, 0.1            # bộ lấy mẫu chính thức của DRAKES (như finetune_selftm.py)
AA = dl.F_ALPHA
MODELS = [("if_pre", "Mô hình gốc", "#8a8984"), ("if_drakes", "DRAKES", "#eb6834")]     # sinh mẫu bằng trọng số công bố của DRAKES
SELFTM = ("selftm", "SELF-TM", "#2a78d6")        # đọc từ file mẫu đã lưu (bộ lấy mẫu flow-matching của DRAKES), không sinh lại
SELFTM_FILE = os.path.join(_HERE, "results", "samples", "F_l0.0125_S2_a.1917_lr1.9e-4_b16_e.0709_t.287_n2_s0.npy")
ALL = MODELS + [SELFTM]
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


def load_net(key):
    sd = dl._f_sd(dl.find_raw(dl.F_MODELS[key]))
    m = FMIF(k_neighbors=F_KNN, has_w_s_ft=any(k.startswith("W_s_ft") for k in sd))
    m.load_state_dict(sd, strict=True)
    return m.eval()


@torch.no_grad()
def fm_sample(net, X, mask, ridx, n):
    """Bộ lấy mẫu flow-matching của DRAKES cho MỘT xương sống (sao chép từ finetune_selftm.fm_sample, bỏ phần batch nhiều protein)."""
    h_V, h_E, E_idx = net.encode(X[None], mask[None], ridx[None])
    h_V, h_E, E_idx, mk = h_V.expand(n, -1, -1), h_E.expand(n, -1, -1, -1), E_idx.expand(n, -1, -1), mask[None].expand(n, -1)
    at = torch.full((n, F_K), F_MASK, dtype=torch.long)
    ts = torch.linspace(FM_MIN_T, 1.0, FM_STEPS)
    t1 = float(ts[0])
    pred1 = at
    for i in range(1, FM_STEPS):
        t2 = float(ts[i])
        dt = t2 - t1
        lp = F.log_softmax(net.decode(h_V, h_E, E_idx, at, mk)[..., :F_MASK], -1)
        pred1 = lp.argmax(-1)
        pl = lp / FM_TEMP
        pl = pl - torch.logsumexp(pl, -1, keepdim=True)
        un = at != F_MASK
        q = torch.zeros(n, F_K, F_MASK + 1)
        q[..., :F_MASK] = torch.where(un.unsqueeze(-1), F.one_hot(at.clamp(max=F_MASK - 1), F_MASK).to(pl.dtype) * dt, pl.exp() * dt)
        q[..., F_MASK] = 1.0 - t2
        gn = 1e-10 - (torch.rand_like(q) + 1e-10).log()
        cf = un.long()
        at = (at * cf + (q / gn).argmax(-1) * (1 - cf)).long()
        t1 = t2
    return pred1


@torch.no_grad()
def ddg(orc, X, mask, ridx, S):
    n = S.shape[0]
    return orc.score(X[None].expand(n, -1, -1, -1), S, mask[None].expand(n, -1), ridx[None].expand(n, -1))


def seq(s, L):
    return "".join(AA[int(i)] if int(i) < len(AA) else "X" for i in s[:L])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=dl.DEFAULT_DATA_DIR)
    ap.add_argument("--out", default=os.path.join(_HERE, "figures"))
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    b = torch.load(os.path.join(dl.work_dir(a.data_dir), "f_bank.pt"), map_location="cpu", weights_only=False)
    j = [i for i, s in enumerate(b["split"]) if s == "test"][0]
    name, L = b["names"][j].replace(".pdb", ""), int(b["L"][j])
    X, mask, ridx, nat = b["X"][j], b["mask"][j], b["ridx"][j], b["nat"][j]
    orc = FOracle(k_neighbors=F_KNN)
    orc.load_state_dict(dl._f_sd(dl.find_raw("orc_eval.pt")), strict=True)
    orc.requires_grad_(False)
    orc.eval()
    d_nat = float(ddg(orc, X, mask, ridx, nat[None])[0])
    te = [i for i, sp in enumerate(b["split"]) if sp == "test"]
    res, allbb = {}, {}
    xs = torch.tensor(np.load(SELFTM_FILE).astype(np.int64))                 # [12 × 128, F_K], xếp theo xương sống kiểm tra
    assert xs.shape[0] == len(te) * 128
    med = []
    for k, jj in enumerate(te):
        Sj = xs[k * 128:k * 128 + a.n]
        dj = ddg(orc, b["X"][jj], b["mask"][jj], b["ridx"][jj], Sj).numpy()
        med.append(float(np.median(dj)))
        if jj == j:
            res[SELFTM[0]] = dict(S=Sj, ddg=dj, match=(Sj[:, :L] == nat[None, :L]).float().numpy())
    allbb[SELFTM[0]] = med
    print(f"SELF-TM      xương sống này: ddG trung vị {np.median(res[SELFTM[0]]['ddg']):+.2f} | %(ddG>0) "
          f"{100 * (res[SELFTM[0]]['ddg'] > 0).mean():.0f} | trùng gốc {100 * res[SELFTM[0]]['match'].mean():.0f}%  ||  "
          f"12 xương sống: trung vị các trung vị {np.median(med):+.2f}")
    for key, lab, col in MODELS:
        torch.manual_seed(a.seed)
        net = load_net(key)
        med = []
        for jj in te:                                    # xương sống đầu tiên (= mẫu đang xem) được lấy mẫu trước
            Sj = fm_sample(net, b["X"][jj], b["mask"][jj], b["ridx"][jj], a.n)
            dj = ddg(orc, b["X"][jj], b["mask"][jj], b["ridx"][jj], Sj).numpy()
            med.append(float(np.median(dj)))
            if jj == j:
                res[key] = dict(S=Sj, ddg=dj, match=(Sj[:, :L] == nat[None, :L]).float().numpy())
        allbb[key] = med
        print(f"{lab:12s} xương sống này: ddG trung vị {np.median(res[key]['ddg']):+.2f} | %(ddG>0) "
              f"{100 * (res[key]['ddg'] > 0).mean():.0f} | trùng gốc {100 * res[key]['match'].mean():.0f}%  ||  "
              f"12 xương sống: trung vị các trung vị {np.median(med):+.2f}")
    print(f"chuỗi tự nhiên: ddG {d_nat:+.2f} ({name}, dài {L})")

    style()
    fig = plt.figure(figsize=(12.5, 10.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 0.8, 0.95], hspace=0.5, wspace=0.18)
    fig.suptitle(f"Một mẫu: xương sống {name} ({L} acid amin) — mô hình thiết kế chuỗi, oracle dự đoán độ bền",
                 x=0.06, ha="left", fontsize=14, fontweight="bold")

    # A. phân bố ddG dự đoán
    ax = fig.add_subplot(gs[0, 0])
    allv = np.concatenate([res[k]["ddg"] for k, _, _ in ALL] + [[d_nat]])
    edges = np.linspace(min(allv.min(), -2.5) - 0.01, max(allv.max(), 2.5) + 0.01, 19)
    w = edges[1] - edges[0]
    for (k, lab, col), off in zip(ALL, (-0.27, 0.0, 0.27)):
        c, _ = np.histogram(res[k]["ddg"], edges)
        ax.bar(edges[:-1] + w / 2 + off * w, c, width=w * 0.26, color=col,
               label=f"{lab}: {100 * (res[k]['ddg'] > 0).mean():.0f}% bền hơn")
    ax.axvline(d_nat, color=INK, lw=1.3, ls="--", label=f"chuỗi tự nhiên ({d_nat:+.2f})".replace(".", ","))
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_title("A  Độ bền dự đoán (ddG)")
    ax.set_xlabel("ddG dự đoán — càng cao càng bền (> 0: bền hơn mốc)")
    ax.set_ylabel(f"số chuỗi (trong {a.n})")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.grid(axis="x", visible=False)

    # B. bối cảnh: 12 xương sống kiểm tra
    ax = fig.add_subplot(gs[0, 1])
    x = np.arange(len(te))
    for (k, lab, col), off in zip(ALL, (-0.27, 0.0, 0.27)):
        ax.bar(x + off, allbb[k], 0.26, color=col, label=f"{lab} (trung vị {np.median(allbb[k]):+.2f})".replace(".", ","))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(-3.1, 5.4)
    ax.text(0, max(allbb[k][0] for k, _, _ in ALL) + 0.12, "▼", ha="center", va="bottom", fontsize=12, color=INK)
    ax.set_xticks(x, [str(i + 1) for i in x])
    ax.set_title("B  Cả 12 xương sống kiểm tra")
    ax.set_xlabel("xương sống (▼ = mẫu đang xem)")
    ax.set_ylabel("ddG trung vị")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.grid(axis="x", visible=False)

    # C. một chuỗi cụ thể: từng vị trí
    ax = fig.add_subplot(gs[1, :])
    rows = [("Tự nhiên", nat, d_nat, "#8a8984", None)]
    for k, lab, col in ALL:
        rows.append((lab, res[k]["S"][0], float(res[k]["ddg"][0]), col, k))
    for r, (lab, s, dv, col, k) in enumerate(rows):
        for i in range(L):
            same = int(s[i]) == int(nat[i])
            ax.add_patch(plt.Rectangle((i, -r), 0.94, 0.86, color=col, alpha=0.22 if (same or k is None) else 0.95, lw=0))
            ax.text(i + 0.47, -r + 0.43, AA[int(s[i])], ha="center", va="center", fontsize=7.4,
                    color=INK if (same or k is None) else "white", family="DejaVu Sans Mono")
        ax.text(-1.0, -r + 0.43, f"{lab}\nddG {dv:+.2f}".replace(".", ","), ha="right", va="center", fontsize=10,
                fontweight="bold", color=INK)
    ax.set_xlim(0, L)
    ax.set_ylim(-len(rows) + 0.9, 1.0)
    ax.axis("off")
    ax.set_title("C  Chuỗi số 0 của mỗi mô hình (ô đậm = khác chuỗi tự nhiên)", loc="left", pad=6)

    # D. từng vị trí
    ax = fig.add_subplot(gs[2, :])
    pos = np.arange(L)
    for (k, lab, col), off in zip(ALL, (-0.27, 0.0, 0.27)):
        ax.bar(pos + off, 100 * res[k]["match"].mean(0), width=0.26, color=col, label=lab)
    ax.set_xlim(-0.8, L - 0.2)
    ax.set_ylim(0, 124)
    ax.set_title("D  Mỗi vị trí: bao nhiêu % chuỗi giữ đúng acid amin tự nhiên")
    ax.set_xlabel("vị trí trong chuỗi")
    ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=10, loc="upper right", ncol=3)
    ax.grid(axis="x", visible=False)

    fig.text(0.06, 0.006, "SELF-TM: cấu hình J_low cao nhất ở λ = 0,0125 (seed 0, 32 chuỗi đầu mỗi xương sống).\n"
             "Mẫu = xương sống đầu tiên của tập kiểm tra (chọn trước, không chọn mẫu đẹp); 32 chuỗi/mô hình, seed 0.", fontsize=9.5, color=INK2, va="bottom")
    fig.subplots_adjust(left=0.13, right=0.97, top=0.93, bottom=0.095)
    out = os.path.join(a.out, "protein_mau.png")
    fig.savefig(out, dpi=170)
    print("đã ghi", out)


if __name__ == "__main__":
    main()
