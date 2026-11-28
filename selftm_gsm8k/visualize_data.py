"""Trực quan hoá ĐẶC ĐIỂM DỮ LIỆU của benchmark GSM8K (toán tiểu học, openai/grade-school-math) — 1 hình: gsm8k_dulieu.png

     A  Số bài ở tập huấn luyện / kiểm tra
     B  Độ dài đề bài (số từ)
     C  Số bước tính của lời giải mẫu (số phép tính <<...>> trong lời giải)
     D  Đáp số lớn cỡ nào (số chữ số) — đúng đáp số mới có reward 1

   Nguồn: data_and_model/gsm8k/{train,test}.jsonl (đi kèm repo). Không cần mô hình, không cần GPU.
   Chạy:  python selftm_gsm8k/visualize_data.py [--data-dir DIR] [--out DIR]"""
import os, re, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, BLUE_L = "#2a78d6", "#79aeea"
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


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def final_answer(a):
    return a.split("####")[-1].strip().replace(",", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(_HERE, "..", "data_and_model"))
    ap.add_argument("--out", default=os.path.join(_HERE, "figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tr, te = (rows(os.path.join(a.data_dir, "gsm8k", f"{s}.jsonl")) for s in ("train", "test"))
    allr = tr + te
    qlen = np.array([len(r["question"].split()) for r in allr])
    steps = np.array([len(re.findall(r"<<", r["answer"])) for r in allr])
    ans = [final_answer(r["answer"]) for r in allr]
    nd = np.array([len(re.sub(r"[^0-9]", "", x.split(".")[0])) for x in ans])
    style()
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 8.4))
    fig.suptitle("Dữ liệu GSM8K: bài toán có lời văn, đáp số là một con số", x=0.06, ha="left", fontsize=14, fontweight="bold")

    n = [len(tr), len(te)]
    bars = ax[0, 0].bar(["huấn luyện", "kiểm tra"], n, color=[BLUE_L, BLUE], width=0.55)
    for r, v in zip(bars, n):
        ax[0, 0].text(r.get_x() + r.get_width() / 2, v + 120, f"{v:,}".replace(",", "."), ha="center", fontsize=11, fontweight="bold")
    ax[0, 0].set_ylim(0, max(n) * 1.14)
    ax[0, 0].set_title("A  Số bài")
    ax[0, 0].set_ylabel("số bài")
    ax[0, 0].grid(axis="x", visible=False)

    edges = np.arange(0, 211, 10)
    c, _ = np.histogram(qlen, edges)
    ax[0, 1].bar(edges[:-1] + 5, c, width=8.6, color=BLUE_L)
    ax[0, 1].axvline(np.median(qlen), color=INK, ls="--", lw=1.2)
    ax[0, 1].text(np.median(qlen) + 3, c.max() * 0.92, f"trung vị {int(np.median(qlen))} từ", fontsize=10)
    ax[0, 1].set_title("B  Độ dài đề bài")
    ax[0, 1].set_xlabel("số từ")
    ax[0, 1].set_ylabel("số bài")
    ax[0, 1].grid(axis="x", visible=False)

    ks = np.arange(1, 9)
    cs = [int(((steps == k) if k < 8 else (steps >= k)).sum()) for k in ks]
    ax[1, 0].bar(ks, cs, width=0.7, color=BLUE)
    for k, v in zip(ks, cs):
        ax[1, 0].text(k, v + 60, f"{100 * v / len(steps):.0f}%", ha="center", fontsize=10)
    ax[1, 0].set_xticks(ks, [str(k) if k < 8 else "8+" for k in ks])
    ax[1, 0].set_ylim(0, max(cs) * 1.14)
    ax[1, 0].set_title("C  Số bước tính của lời giải mẫu")
    ax[1, 0].set_xlabel("số phép tính")
    ax[1, 0].set_ylabel("số bài")
    ax[1, 0].grid(axis="x", visible=False)

    ds = np.arange(1, 6)
    cd = [int(((nd == d) if d < 5 else (nd >= d)).sum()) for d in ds]
    ax[1, 1].bar(ds, cd, width=0.7, color=BLUE)
    for d, v in zip(ds, cd):
        ax[1, 1].text(d, v + 60, f"{100 * v / len(nd):.0f}%", ha="center", fontsize=10)
    ax[1, 1].set_xticks(ds, [str(d) if d < 5 else "5+" for d in ds])
    ax[1, 1].set_ylim(0, max(cd) * 1.14)
    ax[1, 1].set_title("D  Đáp số có mấy chữ số")
    ax[1, 1].set_xlabel("số chữ số (phần nguyên)")
    ax[1, 1].set_ylabel("số bài")
    ax[1, 1].grid(axis="x", visible=False)

    fig.text(0.06, 0.012, "Gộp cả hai tập ở B, C, D (8.792 bài). Reward = 1 nếu đáp số sinh ra đúng, 0 nếu sai.", fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out = os.path.join(a.out, "gsm8k_dulieu.png")
    fig.savefig(out, dpi=170)
    print("đã ghi", out)


if __name__ == "__main__":
    main()
