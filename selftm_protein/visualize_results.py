"""Trực quan hoá KẾT QUẢ benchmark protein (DRAKES inverse folding) — 2 hình:

     protein_sosanh.png  SELF-TM so với DRAKES và SDPO trên 4 thước đo (Pred-ddG, %(ddG>0), scRMSD, %(scRMSD<2))
     protein_selftm.png  Ảnh hưởng của từng siêu tham số của SELF-TM (λ, α, ε, temper, buf, n_sub, lr) lên các chỉ số
     protein_bang.png    Bảng số liệu toàn bộ phương pháp như Bảng 2 của SDPO (11 phương pháp trong bài báo + SELF-TM)

   Nguồn số liệu
     - SELF-TM: selftm_protein/results/results.csv (bản gộp đợt quét S2 của 6 account).
       Số đo lấy từ cột '@fm' = đánh giá lại bằng bộ lấy mẫu flow-matching CHÍNH THỨC của DRAKES (50 bước, 12 protein TEST × 128 chuỗi),
       chính là cách DRAKES và SDPO đo trong bài báo, nên so được. (Pipeline này đã được đối chiếu với số công bố của DRAKES:
       pretrained −0,473 so với −0,544; DRAKES +1,109 so với +1,095 — xem phần đầu finetune_selftm.py.)
       scRMSD (ESMFold) cũng tính trên mẫu của bộ lấy mẫu này, nhưng chỉ có cho 17 trong 26 lần chạy.
     - DRAKES, SDPO, mô hình gốc: selftm_protein/results/published_baselines.csv — số CÔNG BỐ, trung bình 3 seed:
       SDPO (arXiv 2507.04832) Bảng 2; DRAKES (arXiv 2410.13643) Bảng 2 (trùng số DRAKES trong bảng của SDPO).
   Phạm vi: SELF-TM mới chạy seed 0 (18 cấu hình × 2 λ), nên không có phép chọn-rồi-đo-trên-seed-mới như benchmark DNA; hình dùng
   trung vị của 26 lần chạy đủ ngân sách và vẽ từng lần chạy.
   Chạy:  python selftm_protein/visualize_results.py [--results-dir DIR] [--out DIR]"""
import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
C = {"DRAKES": "#eb6834", "SDPO": "#1baf7a", "SELF": "#2a78d6"}          # màu theo thực thể, như hình DNA
GRAYC = "#8a8984"
SHADES = ["#79aeea", "#4b8fe0", "#2a78d6"]                      # nhóm thấp -> cao: nhạt -> đậm
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
FULL = 96000


def style():
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 10.5,
        "xtick.color": INK2, "ytick.color": INK, "xtick.labelsize": 10, "ytick.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "text.color": INK,
        "font.family": "DejaVu Sans"})


def load(results_dir):
    df = pd.read_csv(os.path.join(results_dir, "results.csv"))
    d = df[df.step >= 0]
    key = ["method", "lam", "seed"]
    last = d.sort_values("step").groupby(key).tail(1)
    done = last[(last.calls >= FULL) & last["ddg_med@fm"].notna()].copy()        # lần chạy đủ ngân sách, có số đo bằng bộ lấy mẫu của DRAKES
    fold = df[df.step < 0][key + ["scrmsd", "scrmsd_lt2", "n_fold"]]
    done = done.drop(columns=["scrmsd", "scrmsd_lt2", "n_fold"], errors="ignore").merge(fold, on=key, how="left")
    done["ddg"], done["pos"] = done["ddg_med@fm"], 100 * done["pos_frac@fm"]
    done["seqrec"] = 100 * done["seqrec@fm"]
    done["lt2"] = 100 * done["scrmsd_lt2"]
    pub = pd.read_csv(os.path.join(results_dir, "published_baselines.csv")).set_index("method")
    return done, pub


def bars(ax, items, fmt):
    """Biểu đồ cột: items = [(màu, giá trị, (min, max) hoặc None, in đậm?)]. Không trục y — mỗi cột có nhãn số."""
    n = len(items)
    vals = [it[1] for it in items]
    for i, (c, v, rng, bold) in enumerate(items):
        ax.bar(i, v, width=0.72, color=c, zorder=2)
        if rng is not None:
            ax.plot([i, i], rng, color=INK, lw=1.4, zorder=4)
        y = (rng[1] if rng is not None else v) if v >= 0 else (rng[0] if rng is not None else v)
        ax.annotate(fmt.format(v), (i, y), xytext=(0, 6 if v >= 0 else -6), textcoords="offset points", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=13 if bold else 11.5, fontweight="bold" if bold else "normal")
    lo, hi = min(min(vals), 0), max(max(vals), 0)
    ext = [it[2] for it in items if it[2] is not None]
    if ext:
        lo, hi = min(lo, min(e[0] for e in ext)), max(hi, max(e[1] for e in ext))
    pad = 0.16 * (hi - lo)
    ax.set_ylim(lo - (pad if lo < 0 else 0), hi + pad)
    ax.axhline(0, color=INK2, lw=0.9, zorder=3)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)


def lim(x):
    x = x.dropna()
    return (float(x.min()), float(x.max()))


def fig_sosanh(done, pub, out):
    metrics = [("ddg", "pred_ddg_med", "Độ bền dự đoán ↑", "{:.2f}", True),
               ("pos", "pos_frac_pct", "Chuỗi \"bền\" (%) ↑", "{:.1f}", True),
               ("scrmsd", "scrmsd_med", "Lệch cấu trúc, scRMSD (Å) ↓", "{:.2f}", False),
               ("lt2", "scrmsd_lt2_pct", "Chuỗi gập đúng (%) ↑", "{:.1f}", True)]
    names = [("Mô hình gốc", GRAYC), ("DRAKES", C["DRAKES"]), ("SDPO", C["SDPO"]), ("SELF-TM", C["SELF"])]
    fig, ax = plt.subplots(1, 4, figsize=(16.5, 4.9))
    for a, (k, pk, ttl, fmt, hi) in zip(ax, metrics):
        v = [float(pub.loc[x, pk]) for x in ("Pretrained", "DRAKES", "SDPO")]
        x = done[k].dropna()
        v.append(float(x.median()))
        r = [None, None, None, lim(x)]
        lead = (int(np.argmax(v[1:])) if hi else int(np.argmin(v[1:]))) + 1
        a.set_title(ttl, loc="left", pad=10)
        bars(a, [(names[i][1], v[i], r[i], i == lead) for i in range(4)], fmt)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c in names], labels=[n for n, _ in names], loc="upper center",
               ncol=4, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, 0.955), handlelength=1.2)
    fig.text(0.012, 0.975, "Protein — SELF-TM so với DRAKES và SDPO", fontsize=15, fontweight="bold", va="top")
    fig.text(0.012, 0.012, "Số in đậm = tốt nhất. DRAKES, SDPO, mô hình gốc: số trong bài báo. SELF-TM: trung vị các lần chạy của mình (seed 0); vạch mảnh = min–max.",
             fontsize=9.5, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 0.86), w_pad=2)
    fig.savefig(os.path.join(out, "protein_sosanh.png"), dpi=150)
    plt.close(fig)



KNOBS = [("lam", "λ", "độ cứng KL", "{:.3g}"), ("wstep", "α", "bước tiến", "{:.2f}"), ("eps0", "ε", "trộn mô hình gốc", "{:.2f}"),
         ("temper", "temper", "khởi động KL", "{:.2f}"), ("buf", "buf", "replay buffer", "{:.0f}"),
         ("n_sub", "n_sub", "bước khử nhiễu / đường", "{:.0f}"), ("lr_used", "lr", "learning rate", "{:.2g}")]
STEP_CMP = 188          # điểm so sánh chung: mọi job đều có (ASHA chỉ dừng job SAU điểm này), tức sau 24 064 lần gọi reward


def knob_groups(d, col):
    """Chia các job thành nhóm thấp / vừa / cao theo giá trị siêu tham số `col` (ngưỡng = 1/3 và 2/3 của các giá trị cấu hình)."""
    cfg = d.groupby("method")[col].first() if col != "lam" else pd.Series(sorted(d[col].unique()))
    t1, t2 = np.quantile(cfg.to_numpy(float), [1 / 3, 2 / 3])
    g = np.where(d[col] <= t1, 0, np.where(d[col] > t2, 2, 1))
    return [d[g == k] for k in range(3) if (g == k).any()]


def tint(c, f):
    """Trộn màu c với trắng: f = 1 giữ nguyên màu, f nhỏ hơn thì nhạt hơn."""
    import matplotlib.colors as mc
    return tuple(1 - f * (1 - np.array(mc.to_rgb(c))))


def fig_selftm_knobs(df, metrics, title, foot, fname, out):
    """Mỗi HÀNG = một siêu tham số (nhóm thấp / vừa / cao); mỗi CỘT = một chỉ số đo trên chuỗi do mô hình sinh ra.
       Số trên đầu cột luôn là giá trị CHỈ SỐ của cột đó; giá trị của siêu tham số ghi ở nhãn bên trái."""
    d = df[df.step == STEP_CMP].copy()
    nr, nc = len(KNOBS), len(metrics)
    fig = plt.figure(figsize=(3.2 * nc + 3.4, 1.62 * nr + 1.9))
    gs = fig.add_gridspec(nr, nc + 1, width_ratios=[1.5] + [1] * nc, left=0.02, right=0.99, top=0.855, bottom=0.075, hspace=0.62, wspace=0.12)
    top = {}
    for j, (col, _, _, scale, _, _) in enumerate(metrics):
        d["_" + col] = d[col] * scale
        top[col] = max(float(g["_" + col].median()) for k, *_ in KNOBS for g in knob_groups(d, k)) * 1.3
    for r, (k, name, sub, tf) in enumerate(KNOBS):
        gs_r = knob_groups(d, k)
        la = fig.add_subplot(gs[r, 0])
        la.axis("off")
        la.text(0.0, 0.72, name, fontsize=17, fontweight="bold", va="center")
        la.text(0.0, 0.42, sub, fontsize=10.5, color=INK2, va="center")
        la.text(0.0, 0.14, "thấp → cao:  " + "  ·  ".join(tf.format(float(g[k].median())) for g in gs_r), fontsize=10, color=INK, va="center")
        names3 = ["thấp", "vừa", "cao"] if len(gs_r) == 3 else ["thấp", "cao"]
        shade = [0.5, 0.75, 1.0] if len(gs_r) == 3 else [0.55, 1.0]
        for j, (col, mt, ms, scale, color, fmt) in enumerate(metrics):
            a = fig.add_subplot(gs[r, j + 1])
            for i, g in enumerate(gs_r):
                v = float(g["_" + col].median())
                a.bar(i, v, width=0.68, color=tint(color, shade[i]), zorder=2)
                a.annotate(fmt.format(v), (i, v), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=11, fontweight="bold")
            a.set_xticks(range(len(gs_r)), names3, fontsize=9.5)
            a.set_ylim(0, top[col])
            a.set_yticks([])
            a.grid(False)
            a.spines["left"].set_visible(False)
            a.tick_params(axis="x", length=0)
            if r == 0:
                a.set_title(mt, fontsize=12.5, fontweight="bold", color=color, loc="center", pad=16)
                a.text(0.5, 1.02, ms, transform=a.transAxes, ha="center", va="bottom", fontsize=9.3, color=INK2)
    fig.text(0.012, 0.985, title, fontsize=15, fontweight="bold", va="top")
    fig.text(0.012, 0.94, "Mỗi hàng là một siêu tham số, mỗi cột là một chỉ số đo trên chuỗi do mô hình sinh ra. Số trên đầu cột là giá trị của CHỈ SỐ ở cột đó; "
             "giá trị của siêu tham số ghi ở bên trái.", fontsize=10.2, color=INK2, va="top")
    fig.text(0.012, 0.012, foot, fontsize=9.5, color=INK2, va="bottom")
    fig.savefig(os.path.join(out, fname), dpi=150)
    plt.close(fig)


def draw_table(title, heads, rows, fname, out, note):
    """Bảng số liệu kiểu Bảng 1 / Bảng 2 của SDPO. rows: dict(label, cells, bold, ours) hoặc dict(section=...)."""
    nr = len(rows)
    fig, ax = plt.subplots(figsize=(13.2, 0.46 * nr + 2.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(nr + 1.9, -0.2)
    ax.axis("off")
    x0, x1 = 0.285, 0.995
    cx = [x0 + (i + 0.5) * (x1 - x0) / len(heads) for i in range(len(heads))]
    for x, (en, vi) in zip(cx, heads):
        ax.text(x, 0.35, en, ha="center", va="center", fontsize=11, fontweight="bold")
        ax.text(x, 0.95, vi, ha="center", va="center", fontsize=9, color=INK2)
    ax.plot([0, 1], [1.55, 1.55], color=INK, lw=1.4)
    ax.plot([0, 1], [-0.1, -0.1], color=INK, lw=1.4)
    for i, r in enumerate(rows):
        y = 2.0 + i
        if "section" in r:
            ax.text(0.01, y, r["section"], ha="left", va="center", fontsize=10, color=INK2, style="italic")
            ax.plot([0, 1], [y + 0.5, y + 0.5], color=GRID, lw=0.8)
            continue
        if r.get("ours"):
            ax.add_patch(plt.Rectangle((0, y - 0.5), 1, 1, color="#eaf1fb", zorder=0))
        ax.text(0.01, y, r["label"], ha="left", va="center", fontsize=11.2, fontweight="bold" if r.get("ours") else "normal")
        for x, c, b in zip(cx, r["cells"], r["bold"]):
            ax.text(x, y, c, ha="center", va="center", fontsize=11, fontweight="bold" if b else "normal", color=INK if c != "—" else GRAYC)
    yb = 2.0 + nr - 0.5
    ax.plot([0, 1], [yb, yb], color=INK, lw=1.4)
    fig.text(0.012, 0.985, title, fontsize=14.5, fontweight="bold", va="top")
    fig.text(0.012, 0.012, note, fontsize=9.3, color=INK2, va="bottom")
    fig.subplots_adjust(left=0.012, right=0.988, top=0.93, bottom=0.085)
    fig.savefig(os.path.join(out, fname), dpi=150)
    plt.close(fig)


def fmt_sd(sd):
    """Độ lệch chuẩn: 1 chữ số thập phân nếu ≥ 1, 2 nếu ≥ 0,1, còn lại 2 chữ số có nghĩa (giống cách bài báo ghi)."""
    return f"{sd:.1f}" if sd >= 1 else (f"{sd:.2f}" if sd >= 0.1 else f"{sd:.2g}")


def cell(v, sd, f):
    """'giá trị (độ lệch chuẩn)' như trong bài báo; thiếu số thì '—'."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    s = f.format(v)
    return s if sd is None or (isinstance(sd, float) and np.isnan(sd)) else f"{s} ({fmt_sd(sd)})"


def best_flags(cols, higher):
    """cols: list các cột (list số hoặc None); trả cờ in đậm = tốt nhất mỗi cột."""
    out = []
    for vals, hi in zip(cols, higher):
        ok = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
        b = (max(ok) if hi else min(ok)) if ok else None
        out.append([v is not None and b is not None and not (isinstance(v, float) and np.isnan(v)) and abs(v - b) < 1e-12 for v in vals])
    return out


def fig_selftm(df, out):
    d = df[df.step >= 0].copy()
    metrics = [("ddg_med", "Độ bền dự đoán ↑", "chuỗi bền cỡ nào (Pred-ddG)", 1.0, "#2a78d6", "{:.2f}"),
               ("pos_frac", "Chuỗi \"bền\" ↑", "% chuỗi có ddG > 0", 100.0, "#eb6834", "{:.0f}"),
               ("KL_path", "Mức thay đổi ↓", "lệch mô hình gốc bao nhiêu (KL_path)", 1.0, "#eda100", "{:.0f}")]
    fig_selftm_knobs(d, metrics, "Protein — mỗi siêu tham số của SELF-TM ảnh hưởng thế nào tới chuỗi sinh ra",
                     "Cột = trung vị các lần chạy trong nhóm (đợt quét S2), đo sau 24 000 lần gọi reward (1/4 ngân sách) bằng bộ lấy mẫu của SELF-TM. "
                     "Chỉ 34 lần chạy nên mỗi nhóm vài lần.", "protein_selftm.png", out)


def fig_bang(done, pub, out):
    order = ["Pretrained", "CG", "SMC", "TDS", "CFG", "D2-DPO", "VRPO", "DDPP-IS", "DRAKES", "diffu-GRPO", "SDPO"]
    pcols = [("pred_ddg_med", "pred_ddg_sd", "{:.3f}"), ("pos_frac_pct", "pos_frac_sd", "{:.1f}"), ("scrmsd_med", "scrmsd_sd", "{:.3f}"),
             ("scrmsd_lt2_pct", "scrmsd_lt2_sd", "{:.1f}"), ("success_rate_pct", "success_rate_sd", "{:.1f}"), ("entropy_med", "entropy_sd", "{:.1f}")]
    n_run = len(done)
    mine = [float(done.ddg.median()), float(done.pos.median()), float(done.scrmsd.median()), float(done.lt2.median()), None, None]
    allv = [[float(pub.loc[m, pk]) for m in order] + [mine[c]] for c, (pk, _, _) in enumerate(pcols)]
    bold = best_flags(allv, [True, True, False, True, True, True])
    rows = [dict(section="Số trong bài báo (3 seed)")]
    for i, m in enumerate(order):
        rows.append(dict(label=m, cells=[cell(float(pub.loc[m, pk]), float(pub.loc[m, sk]), f) for pk, sk, f in pcols], bold=[bold[c][i] for c in range(6)]))
    rows.append(dict(section="Kết quả của mình"))
    i = len(order)
    rows.append(dict(label=f"SELF-TM (trung vị {n_run} lần chạy)", ours=True,
                     cells=[cell(mine[c], None, pcols[c][2]) for c in range(6)], bold=[bold[c][i] for c in range(6)]))
    heads = [("Pred-ddG ↑", "độ bền"), ("%(ddG>0) ↑", "chuỗi bền"), ("scRMSD ↓", "lệch cấu trúc (Å)"), ("%(scRMSD<2) ↑", "chuỗi gập đúng"),
             ("Success Rate ↑", "bền và gập đúng"), ("Entropy ↑", "độ đa dạng")]
    draw_table("Protein — bảng so sánh các phương pháp (như Bảng 2 của SDPO)", heads, rows, "protein_bang.png", out,
               "In đậm = tốt nhất mỗi cột (tính cả SELF-TM). Ngoặc = độ lệch chuẩn giữa các seed. \"—\" = chưa tính.\n"
               f"SELF-TM: trung vị {n_run} lần chạy đủ ngân sách (seed 0, bộ lấy mẫu của DRAKES); scRMSD chỉ có cho {int(done.scrmsd.notna().sum())} lần.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default=os.path.join(_HERE, "results"))
    ap.add_argument("--out", default=os.path.join(_HERE, "figures"))
    a = ap.parse_args()
    style()
    os.makedirs(a.out, exist_ok=True)
    done, pub = load(a.results_dir)
    print(f"{len(done)} lần chạy đủ ngân sách có số đo @fm; {int(done.scrmsd.notna().sum())} có scRMSD")
    fig_sosanh(done, pub, a.out)
    fig_selftm(pd.read_csv(os.path.join(a.results_dir, "results.csv")), a.out)
    fig_bang(done, pub, a.out)
    print("đã ghi 3 hình vào", a.out)


if __name__ == "__main__":
    main()
