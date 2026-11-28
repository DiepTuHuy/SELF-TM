"""Trực quan hoá KẾT QUẢ benchmark protein (DRAKES inverse folding) — 3 hình:

     protein_selftm.png  Ảnh hưởng của từng siêu tham số của SELF-TM (λ, α, ε, temper, buf, n_sub, lr) lên các chỉ số
     protein_sosanh.png  Biểu đồ cột so sánh SELF-TM với DRAKES và SDPO (4 thước đo SELF-TM đã tính)
     protein_tatca.png   Biểu đồ cột so sánh toàn bộ phương pháp của Bảng 2 SDPO (11 phương pháp trong bài báo + SELF-TM)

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


def hbars(fig_title, panels, rows, fname, out, note, legend):
    """Biểu đồ cột ngang so sánh TẤT CẢ phương pháp: mỗi ô = một thước đo, mỗi hàng = một phương pháp (thứ tự cố định như trong bảng của SDPO).
       rows: list dict(label, color, hatch, ours). panels: list dict(title, vals (cùng thứ tự rows, None = chưa tính), fmt, higher)."""
    n = len(rows)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 0.43 * n + 4.6), sharey=True)
    for a, pn in zip(axes.ravel(), panels):
        vals = pn["vals"]
        ok = [v for v in vals if v is not None]
        best = (max(ok) if pn["higher"] else min(ok))
        for i, (r, v) in enumerate(zip(rows, vals)):
            if v is None:
                a.text(0, i, "—", ha="left", va="center", fontsize=11, color=GRAYC)
                continue
            a.barh(i, v, height=0.72, color=r["color"], hatch=r.get("hatch"), edgecolor=SURF if not r.get("hatch") else "#ffffff", linewidth=0, zorder=2)
            isb = abs(v - best) < 1e-12
            a.annotate(pn["fmt"].format(v), (v, i), xytext=(5 if v >= 0 else -5, 0), textcoords="offset points",
                       ha="left" if v >= 0 else "right", va="center", fontsize=11 if isb else 10, fontweight="bold" if isb else "normal")
        lo, hi = min([0] + ok), max([0] + ok)
        span = hi - lo
        a.set_xlim(lo - (0.18 * span if lo < 0 else 0), hi + 0.2 * span)
        a.axvline(0, color=INK2, lw=0.9, zorder=3)
        a.set_title(pn["title"], loc="left", fontsize=12.5, fontweight="bold", pad=8)
        a.set_xticks([])
        a.grid(False)
        a.spines["bottom"].set_visible(False)
    axes[0, 0].set_ylim(n - 0.4, -0.7)
    axes[0, 0].set_yticks(range(n), [r["label"] for r in rows], fontsize=10.5)
    axes[1, 0].set_yticks(range(n), [r["label"] for r in rows], fontsize=10.5)
    for a in axes.ravel():
        a.tick_params(axis="y", length=0)
    for r_ in (0, 1):
        for i, t in enumerate(axes[r_, 0].get_yticklabels()):
            t.set_fontweight("bold" if rows[i].get("ours") else "normal")
    fig.text(0.012, 0.985, fig_title, fontsize=15, fontweight="bold", va="top")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c in legend], labels=[l for l, _ in legend], loc="upper center",
               ncol=len(legend), frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.955), handlelength=1.2)
    fig.text(0.012, 0.012, note, fontsize=9.5, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 0.9), h_pad=2.2, w_pad=1.2)
    fig.savefig(os.path.join(out, fname), dpi=150)
    plt.close(fig)


def fig_selftm(df, out):
    d = df[df.step >= 0].copy()
    metrics = [("ddg_med", "Độ bền dự đoán ↑", "chuỗi bền cỡ nào (Pred-ddG)", 1.0, "#2a78d6", "{:.2f}"),
               ("pos_frac", "Chuỗi \"bền\" ↑", "% chuỗi có ddG > 0", 100.0, "#eb6834", "{:.0f}"),
               ("KL_path", "Mức thay đổi ↓", "lệch mô hình gốc bao nhiêu (KL_path)", 1.0, "#eda100", "{:.0f}")]
    fig_selftm_knobs(d, metrics, "Protein — mỗi siêu tham số của SELF-TM ảnh hưởng thế nào tới chuỗi sinh ra",
                     "Cột = trung vị các lần chạy trong nhóm (đợt quét S2), đo sau 24 000 lần gọi reward (1/4 ngân sách) bằng bộ lấy mẫu của SELF-TM. "
                     "Chỉ 34 lần chạy nên mỗi nhóm vài lần.", "protein_selftm.png", out)


def fig_tatca(done, pub, out):
    order = ["Pretrained", "CG", "SMC", "TDS", "CFG", "D2-DPO", "VRPO", "DDPP-IS", "DRAKES", "diffu-GRPO", "SDPO"]
    n_run = len(done)
    mine = {"pred_ddg_med": float(done.ddg.median()), "pos_frac_pct": float(done.pos.median()), "scrmsd_med": float(done.scrmsd.median()),
            "scrmsd_lt2_pct": float(done.lt2.median()), "success_rate_pct": None, "entropy_med": None}
    own = {"DRAKES": C["DRAKES"], "SDPO": C["SDPO"], "Pretrained": GRAYC}
    rows = [dict(label=m, color=own.get(m, "#cfcec8")) for m in order] + [dict(label="SELF-TM", color=C["SELF"], ours=True)]
    def vals(pk):
        return [float(pub.loc[m, pk]) for m in order] + [mine[pk]]
    panels = [dict(title="Độ bền dự đoán (Pred-ddG) ↑", vals=vals("pred_ddg_med"), fmt="{:.2f}", higher=True),
              dict(title="Chuỗi \"bền\" (%(ddG>0)) ↑", vals=vals("pos_frac_pct"), fmt="{:.1f}", higher=True),
              dict(title="Lệch cấu trúc (scRMSD, Å) ↓", vals=vals("scrmsd_med"), fmt="{:.2f}", higher=False),
              dict(title="Chuỗi gập đúng (%(scRMSD<2)) ↑", vals=vals("scrmsd_lt2_pct"), fmt="{:.1f}", higher=True),
              dict(title="Bền và gập đúng (Success Rate) ↑", vals=vals("success_rate_pct"), fmt="{:.1f}", higher=True),
              dict(title="Độ đa dạng (Entropy) ↑", vals=vals("entropy_med"), fmt="{:.1f}", higher=True)]
    hbars("Protein — so sánh toàn bộ phương pháp", panels, rows, "protein_tatca.png", out,
          f"Số in đậm = tốt nhất mỗi thước đo. Bài báo: 3 seed. SELF-TM: trung vị {n_run} lần chạy đủ ngân sách (seed 0, bộ lấy mẫu của DRAKES); \"—\" = chưa tính.",
          [("SELF-TM", C["SELF"]), ("DRAKES", C["DRAKES"]), ("SDPO", C["SDPO"]), ("phương pháp khác", "#cfcec8"), ("mô hình gốc", GRAYC)])


def vbars(fig_title, panels, bars, fname, out, note):
    """Biểu đồ cột dọc 2×2: mỗi ô = một thước đo, mỗi cột = một phương pháp (cùng thứ tự và màu ở mọi ô). Số in đậm = tốt nhất.
       bars: list dict(label, color). panels: list dict(title, vals (cùng thứ tự bars), fmt, higher)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    x = np.arange(len(bars))
    for a, pn in zip(axes.ravel(), panels):
        v = np.array(pn["vals"], float)
        best = v.max() if pn["higher"] else v.min()
        lo, hi = min(0.0, v.min()), max(0.0, v.max())
        span = (hi - lo) or 1.0
        for i, (b, val) in enumerate(zip(bars, v)):
            a.bar(i, val, width=0.62, color=b["color"], zorder=2)
            isb = abs(val - best) < 1e-12
            a.annotate(pn["fmt"].format(val), (i, val), xytext=(0, 4 if val >= 0 else -4), textcoords="offset points",
                       ha="center", va="bottom" if val >= 0 else "top", fontsize=13 if isb else 11.5, fontweight="bold" if isb else "normal")
        a.set_ylim(lo - (0.16 * span if lo < 0 else 0), hi + 0.16 * span)
        a.axhline(0, color=INK2, lw=0.9, zorder=3)
        a.set_xticks(x, [b["label"] for b in bars], fontsize=10.5)
        for t, b in zip(a.get_xticklabels(), bars):
            t.set_fontweight("bold" if b.get("ours") else "normal")
        a.set_yticks([])
        a.grid(False)
        a.spines["left"].set_visible(False)
        a.tick_params(axis="x", length=0)
        a.set_title(pn["title"], loc="left", fontsize=13, fontweight="bold", pad=10)
    fig.text(0.012, 0.985, fig_title, fontsize=15, fontweight="bold", va="top")
    import textwrap
    fig.text(0.012, 0.012, "\n".join(textwrap.wrap(note, 135)), fontsize=9.5, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.075, 1, 0.94), h_pad=2.6, w_pad=2.0)
    fig.savefig(os.path.join(out, fname), dpi=150)
    plt.close(fig)


def fig_sosanh(done, pub, out):
    """So sánh trực tiếp SELF-TM với DRAKES và SDPO (số công bố, trung bình 3 seed) trên 4 thước đo mà SELF-TM đã tính."""
    mine = {"pred_ddg_med": float(done.ddg.median()), "pos_frac_pct": float(done.pos.median()), "scrmsd_med": float(done.scrmsd.median()),
            "scrmsd_lt2_pct": float(done.lt2.median())}
    bars = [dict(label="DRAKES", color=C["DRAKES"]), dict(label="SDPO", color=C["SDPO"]), dict(label="SELF-TM", color=C["SELF"], ours=True)]
    def vals(pk):
        return [float(pub.loc["DRAKES", pk]), float(pub.loc["SDPO", pk]), mine[pk]]
    panels = [dict(title="Độ bền dự đoán (Pred-ddG) ↑", vals=vals("pred_ddg_med"), fmt="{:.2f}", higher=True),
              dict(title="Chuỗi \"bền\" (%(ddG>0)) ↑", vals=vals("pos_frac_pct"), fmt="{:.1f}", higher=True),
              dict(title="Lệch cấu trúc (scRMSD, Å) ↓", vals=vals("scrmsd_med"), fmt="{:.2f}", higher=False),
              dict(title="Chuỗi gập đúng (%(scRMSD<2)) ↑", vals=vals("scrmsd_lt2_pct"), fmt="{:.1f}", higher=True)]
    vbars("Protein — SELF-TM so với DRAKES và SDPO", panels, bars, "protein_sosanh.png", out,
          f"Số in đậm = tốt nhất mỗi thước đo. DRAKES, SDPO: số công bố (3 seed). SELF-TM: trung vị {len(done)} lần chạy đủ ngân sách (seed 0, "
          "bộ lấy mẫu của DRAKES). SELF-TM chưa tính Success Rate và Entropy.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default=os.path.join(_HERE, "results"))
    ap.add_argument("--out", default=os.path.join(_HERE, "figures"))
    a = ap.parse_args()
    style()
    os.makedirs(a.out, exist_ok=True)
    done, pub = load(a.results_dir)
    print(f"{len(done)} lần chạy đủ ngân sách có số đo @fm; {int(done.scrmsd.notna().sum())} có scRMSD")
    fig_selftm(pd.read_csv(os.path.join(a.results_dir, "results.csv")), a.out)
    fig_tatca(done, pub, a.out)
    fig_sosanh(done, pub, a.out)
    print("đã ghi 3 hình vào", a.out)


if __name__ == "__main__":
    main()
