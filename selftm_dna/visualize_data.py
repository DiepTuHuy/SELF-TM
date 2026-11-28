"""Trực quan hoá ĐẶC ĐIỂM DỮ LIỆU của benchmark DNA (Gosai et al. 2023, qua DRAKES) — 1 hình: dna_dulieu.png

     A  Hoạt tính HepG2 của 735 156 đoạn DNA (cột = số đoạn, trục dọc log): phần lớn gần 0, đuôi dài tới 8,6
     B  Hoạt tính trung bình ở 3 dòng tế bào (dữ liệu có 3 nhãn / đoạn; bài toán chỉ tối ưu HepG2)
     C  Tỉ lệ A/C/G/T: toàn bộ so với 735 đoạn hoạt tính cao nhất (top 0,1%)
     D  10 chuỗi 3 nt (3-mer) giàu nhất ở top 0,1% so với toàn bộ — chính là "DNA tự nhiên" mà thước đo 3-mer so khớp

   Nguồn: data_and_model/mdlm/gosai_data/processed_data/gosai_all.csv(.gz) (bản của DRAKES, đi kèm repo).
   Chạy:  python selftm_dna/visualize_data.py [--data-dir DIR] [--out DIR]"""
import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, BLUE_L, GRAYC = "#2a78d6", "#79aeea", "#8a8984"
NT = {"A": "#1baf7a", "C": "#2a78d6", "G": "#e0a21b", "T": "#eb6834"}      # màu theo nucleotide, dùng lại ở hình mẫu
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def style():
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 12.5,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 10.5,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "text.color": INK,
        "font.family": "DejaVu Sans"})


def find_csv(data_dir):
    rel = os.path.join("mdlm", "gosai_data", "processed_data", "gosai_all.csv")
    for d in (data_dir, os.path.join(_HERE, "..", "data_and_model")):
        for ext in ("", ".gz"):
            p = os.path.join(d, rel + ext)
            if os.path.exists(p):
                return p
    raise FileNotFoundError("không thấy gosai_all.csv(.gz); chạy: python selftm_dna/dataloader_gosai.py")


def tokens(seqs):
    lut = np.full(256, 255, dtype=np.uint8)
    for i, ch in enumerate("ACGT"):
        lut[ord(ch)] = i
    t = lut[np.frombuffer("".join(seqs).encode(), dtype=np.uint8)].reshape(len(seqs), -1).astype(np.int64)
    assert t.max() < 4
    return t


def kmer3(t):
    idx = t[:, :-2] * 16 + t[:, 1:-1] * 4 + t[:, 2:]
    return np.bincount(idx.ravel(), minlength=64).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(_HERE, "..", "data_and_model"))
    ap.add_argument("--out", default=os.path.join(_HERE, "figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(find_csv(a.data_dir), usecols=["seq", "hepg2", "k562", "sknsh"])
    n, L = len(df), len(df.seq.iloc[0])
    h = df.hepg2.to_numpy()
    thr = float(np.quantile(h, 0.999))
    top = df[h > thr]
    t_all, t_top = tokens(df.seq.tolist()), tokens(top.seq.tolist())
    style()
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 8.4))
    fig.suptitle("Dữ liệu DNA: " + f"{n:,}".replace(",", ".") + f" đoạn enhancer dài {L} nt, mỗi đoạn có hoạt tính đo ở 3 dòng tế bào",
                 x=0.06, ha="left", fontsize=14, fontweight="bold")

    # A. phân bố hoạt tính HepG2
    ax0 = ax[0, 0]
    edges = np.linspace(min(h.min(), -1.5), h.max(), 46)
    cnt, _ = np.histogram(h, edges)
    w = edges[1] - edges[0]
    ax0.bar(edges[:-1] + w / 2, cnt, width=w * 0.88, color=BLUE_L)
    hi = edges[:-1] + w / 2 > thr
    ax0.bar(edges[:-1][hi] + w / 2, cnt[hi], width=w * 0.88, color=BLUE)
    ax0.set_yscale("log")
    ax0.axvline(thr, color=INK, lw=1.2, ls="--")
    ax0.text(thr + 0.12, cnt.max() * 0.35, f"top 0,1%\n(≥ {thr:.1f})".replace(".", ","), fontsize=10, color=INK, va="top")
    ax0.set_title("A  Hoạt tính HepG2")
    ax0.set_xlabel("hoạt tính (càng cao càng tốt)")
    ax0.set_ylabel("số đoạn DNA (thang log)")

    # B. trung bình theo dòng tế bào
    ax1 = ax[0, 1]
    names, vals = ["HepG2", "K562", "SKNSH"], [df.hepg2.mean(), df.k562.mean(), df.sknsh.mean()]
    top_vals = [top.hepg2.mean(), top.k562.mean(), top.sknsh.mean()]
    x = np.arange(3)
    b1 = ax1.bar(x - 0.2, vals, 0.38, color=BLUE_L, label="toàn bộ")
    b2 = ax1.bar(x + 0.2, top_vals, 0.38, color=BLUE, label="top 0,1% HepG2")
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}".replace(".", ","),
                 ha="center", fontsize=10, color=INK)
    ax1.set_xticks(x, names)
    ax1.set_title("B  Hoạt tính trung bình")
    ax1.set_ylabel("hoạt tính")
    ax1.set_ylim(0, 9.4)
    ax1.legend(frameon=False, loc="upper left", fontsize=10, ncol=2)
    ax1.grid(axis="x", visible=False)

    # C. thành phần nucleotide
    ax2 = ax[1, 0]
    fa = np.bincount(t_all.ravel(), minlength=4) / t_all.size * 100
    ft = np.bincount(t_top.ravel(), minlength=4) / t_top.size * 100
    x = np.arange(4)
    c1 = ax2.bar(x - 0.2, fa, 0.38, color=[NT[k] for k in "ACGT"], alpha=0.45, label="toàn bộ")
    c2 = ax2.bar(x + 0.2, ft, 0.38, color=[NT[k] for k in "ACGT"], label="top 0,1% HepG2")
    for b in list(c1) + list(c2):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.0f}%", ha="center", fontsize=10)
    ax2.set_xticks(x, list("ACGT"))
    ax2.set_ylim(0, max(fa.max(), ft.max()) * 1.18)
    ax2.set_title("C  Tỉ lệ từng nucleotide")
    ax2.set_ylabel("% vị trí")
    ax2.grid(axis="x", visible=False)
    ax2.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GRAYC, alpha=0.45), plt.Rectangle((0, 0), 1, 1, color=GRAYC)],
               labels=["toàn bộ (nhạt)", "top 0,1% (đậm)"], frameon=False, loc="upper right", fontsize=10)

    # D. 3-mer giàu nhất ở top
    ax3 = ax[1, 1]
    pa, pt = kmer3(t_all), kmer3(t_top)
    pa, pt = pa / pa.sum(), pt / pt.sum()
    enr = pt / pa
    order = np.argsort(-enr)[:10][::-1]
    lab = ["ACGT"[i // 16] + "ACGT"[(i // 4) % 4] + "ACGT"[i % 4] for i in order]
    bars = ax3.barh(np.arange(10), enr[order], color=BLUE, height=0.7)
    for b, v in zip(bars, enr[order]):
        ax3.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:.1f}×".replace(".", ","), va="center", fontsize=10)
    ax3.set_yticks(np.arange(10), lab, family="DejaVu Sans Mono")
    ax3.axvline(1, color=INK, lw=1)
    ax3.set_xlim(0, enr[order].max() * 1.15)
    ax3.set_title("D  3-mer giàu nhất ở top 0,1%")
    ax3.set_xlabel("gấp mấy lần so với toàn bộ (1× = như nhau)")
    ax3.grid(axis="y", visible=False)

    fig.text(0.06, 0.012, "Màu đậm = top 0,1% HepG2 (735 đoạn). Thước đo 3-mer của bài so phổ 3-mer của mẫu sinh ra với phổ của nhóm này.",
             fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    p = os.path.join(a.out, "dna_dulieu.png")
    fig.savefig(p, dpi=170)
    print("đã ghi", p)


if __name__ == "__main__":
    main()
