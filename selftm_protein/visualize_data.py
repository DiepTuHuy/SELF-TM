"""Trực quan hoá ĐẶC ĐIỂM DỮ LIỆU của benchmark protein (ProteinDPO qua DRAKES) — 1 hình: protein_dulieu.png

     A  Số xương sống (backbone) ở 3 tập: huấn luyện / kiểm định / kiểm tra (mô hình chỉ được huấn luyện trên tập huấn luyện)
     B  Độ dài protein (số acid amin) — rất ngắn: 33 đến 74
     C  Nguồn gốc xương sống: protein tự nhiên (mã PDB) hay protein thiết kế trên máy
     D  Thành phần 20 acid amin của chuỗi gốc (wild-type) — chuỗi mà thước đo "seq-recovery" so khớp

   Nguồn: data_and_model/selftm_processed/protein/f_bank.pt (dựng bởi dataloader_proteindpo.py từ 3 pickle ProteinDPO + PDB).
   Chạy:  python selftm_protein/visualize_data.py [--data-dir DIR] [--out DIR]"""
import os, re, argparse
from collections import Counter
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, BLUE_L, GRAYC = "#2a78d6", "#79aeea", "#8a8984"
SPLIT_C = {"train": "#79aeea", "valid": "#e0a21b", "test": "#2a78d6"}
SPLIT_VN = {"train": "huấn luyện", "valid": "kiểm định", "test": "kiểm tra"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
AA = "ACDEFGHIKLMNPQRSTVWY"


def style():
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 12.5,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 10.5,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 10, "ytick.labelsize": 10.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "text.color": INK,
        "font.family": "DejaVu Sans"})


def origin(name):
    """Tên file PDB -> nguồn gốc: mã PDB 4 ký tự = tự nhiên; EEHEE/EHEE/HEEH/HHH = mini-protein thiết kế (Rocklin); còn lại = thiết kế khác."""
    n = name.replace(".pdb", "")
    if re.match(r"^[0-9][A-Za-z0-9]{3}$", n):
        return "Tự nhiên (PDB)"
    if n.startswith(("EEHEE", "EHEE", "HEEH", "HHH")):
        return "Thiết kế: mini-protein"
    return "Thiết kế: khác"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(_HERE, "..", "data_and_model"))
    ap.add_argument("--out", default=os.path.join(_HERE, "figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.data_dir, "selftm_processed", "protein", "f_bank.pt")
    if not os.path.exists(p):
        raise FileNotFoundError(p + " — chạy: python selftm_protein/dataloader_proteindpo.py")
    b = torch.load(p, map_location="cpu", weights_only=False)
    names, split, L, nat, mask = b["names"], np.array(b["split"]), b["L"].numpy(), b["nat"].numpy(), b["mask"].numpy()
    sp = ["train", "valid", "test"]
    style()
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 8.4))
    fig.suptitle(f"Dữ liệu protein: {len(names)} xương sống, mỗi cái cần một chuỗi acid amin gấp lại đúng hình dạng đó",
                 x=0.06, ha="left", fontsize=14, fontweight="bold")

    # A. số xương sống theo tập
    n = [int((split == s).sum()) for s in sp]
    bars = ax[0, 0].bar([SPLIT_VN[s] for s in sp], n, color=[SPLIT_C[s] for s in sp], width=0.6)
    for r, v in zip(bars, n):
        ax[0, 0].text(r.get_x() + r.get_width() / 2, v + 5, str(v), ha="center", fontsize=11, fontweight="bold")
    ax[0, 0].set_ylim(0, max(n) * 1.14)
    ax[0, 0].set_title("A  Số xương sống mỗi tập")
    ax[0, 0].set_ylabel("số protein")
    ax[0, 0].grid(axis="x", visible=False)

    # B. độ dài
    edges = np.arange(30, 80, 4)
    bottom = np.zeros(len(edges) - 1)
    for s in sp:
        c, _ = np.histogram(L[split == s], edges)
        ax[0, 1].bar(edges[:-1] + 2, c, width=3.4, bottom=bottom, color=SPLIT_C[s], label=SPLIT_VN[s])
        bottom += c
    ax[0, 1].set_title("B  Độ dài protein")
    ax[0, 1].set_xlabel("số acid amin")
    ax[0, 1].set_ylabel("số protein")
    ax[0, 1].legend(frameon=False, fontsize=10, loc="upper right")
    ax[0, 1].grid(axis="x", visible=False)

    # C. nguồn gốc xương sống
    orgs = ["Tự nhiên (PDB)", "Thiết kế: mini-protein", "Thiết kế: khác"]
    cnt = Counter((origin(nm), s) for nm, s in zip(names, split))
    left = np.zeros(3)
    for s in sp:
        v = np.array([cnt[(o, s)] for o in orgs], dtype=float)
        ax[1, 0].barh(np.arange(3), v, left=left, color=SPLIT_C[s], height=0.62, label=SPLIT_VN[s])
        left += v
    for i, o in enumerate(orgs):
        ax[1, 0].text(left[i] + 4, i, str(int(left[i])), va="center", fontsize=11, fontweight="bold")
    ax[1, 0].set_yticks(np.arange(3), orgs)
    ax[1, 0].invert_yaxis()
    ax[1, 0].set_xlim(0, left.max() * 1.12)
    ax[1, 0].set_title("C  Nguồn gốc xương sống")
    ax[1, 0].set_xlabel("số protein")
    ax[1, 0].grid(axis="y", visible=False)
    ax[1, 0].legend(frameon=False, fontsize=10, loc="lower right")

    # D. thành phần acid amin của chuỗi gốc (chỉ vị trí thật, mọi tập)
    tok = nat[mask > 0.5]
    freq = np.bincount(tok[tok < 20], minlength=20) / max(1, int((tok < 20).sum())) * 100
    order = np.argsort(-freq)
    cols = [BLUE if freq[i] >= freq.mean() else BLUE_L for i in order]
    ax[1, 1].bar(np.arange(20), freq[order], color=cols, width=0.72)
    ax[1, 1].set_xticks(np.arange(20), [AA[i] for i in order], family="DejaVu Sans Mono")
    ax[1, 1].axhline(5, color=INK, lw=1, ls="--")
    ax[1, 1].text(19.4, 5.25, "đều nhau = 5%", ha="right", fontsize=9.5, color=INK2)
    ax[1, 1].set_title("D  Thành phần acid amin của chuỗi gốc")
    ax[1, 1].set_ylabel("% vị trí")
    ax[1, 1].grid(axis="x", visible=False)

    fig.text(0.06, 0.012, "Mô hình học trên tập huấn luyện; mọi số trong bài báo đo trên 12 xương sống tập kiểm tra. "
             "Mỗi chữ cái ở D là một acid amin.", fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out = os.path.join(a.out, "protein_dulieu.png")
    fig.savefig(out, dpi=170)
    print("đã ghi", out)


if __name__ == "__main__":
    main()
