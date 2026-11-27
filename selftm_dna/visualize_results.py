"""Trực quan hoá KẾT QUẢ benchmark DNA — 2 hình:

     dna_sosanh.png  SELF-TM so với DRAKES và SDPO trên 4 thước đo (Pred-Activity, ATAC-Acc, tương quan 3-mer, log-likelihood)
     dna_selftm.png  Ảnh hưởng của từng siêu tham số của SELF-TM (λ, α, ε, temper, buf, n_sub, lr) lên các chỉ số (đợt quét S2)
     dna_bang.png    Bảng số liệu toàn bộ phương pháp như Bảng 1 của SDPO (11 phương pháp trong bài báo + SELF-TM + RKL-PPO, WDCE mình chạy)

   Nguồn số liệu
     - SELF-TM: selftm_dna/results/results.csv (kết quả đã chạy, bản gộp D1 + D2 + đợt quét S2).
     - DRAKES, SDPO, mô hình gốc: selftm_dna/results/published_baselines.csv — số CÔNG BỐ trong bài báo, trung bình 3 seed:
       SDPO (arXiv 2507.04832) Bảng 1; DRAKES (arXiv 2410.13643) Bảng 1 (trùng số DRAKES trong bảng của SDPO).
   Hai điểm SELF-TM trong hình so sánh:
     (1) λ = 0,2, cấu hình CHỐT TRƯỚC (cách chọn trong log.txt: cấu hình J_low cao nhất trên seed 0–1), đo trên 3 seed mới 2–4;
     (2) λ = 0,05 của đợt quét S2: cấu hình J_low cao nhất trên seed 0–1, đo trên chính hai seed đó (nên hơi lạc quan), đọc theo
         bộ lấy mẫu của DRAKES ('@mdlm'). λ = 0,05 được chọn vì ở đó mô hình lệch π_old xa gần bằng DRAKES (KL_path 28,5 so với 30,8).
   Chạy:  python selftm_dna/visualize_results.py [--results-dir DIR] [--out DIR]"""
import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
#  màu theo THỰC THỂ (bảng màu tham chiếu của skill dataviz), giữ nguyên ở mọi hình
C = {"DRAKES": "#eb6834", "SDPO": "#1baf7a", "SELF": "#2a78d6", "SELF2": "#79aeea"}
GRAYC = "#8a8984"
SHADES = ["#79aeea", "#4b8fe0", "#2a78d6"]                      # nhóm thấp -> cao: nhạt -> đậm
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
TUNE, FRESH, FULL = [0, 1], [2, 3, 4], 96000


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
    df = df[df.step >= 0].copy()
    final = df[df.kind != "ref"].sort_values("step").groupby(["ver", "method", "lam", "seed"]).tail(1)
    ref = df[(df.kind == "ref") & df.method.str.endswith("@mdlm")]
    pub = pd.read_csv(os.path.join(results_dir, "published_baselines.csv")).set_index("method")
    return df, final, ref, pub


def selftm_points(final):
    """Hai điểm SELF-TM của hình so sánh (xem phần đầu file). Trả {tên: DataFrame các lần chạy với 4 cột chuẩn}."""
    f = final[(final.kind == "self") & (final.lam == 0.2) & final.ver.isin(["d1", "d2"])]
    best = f[f.seed.isin(TUNE)].groupby("method").J_low.mean().idxmax()
    a = final[(final.method == best) & (final.lam == 0.2) & final.seed.isin(FRESH)]
    A = pd.DataFrame(dict(act=a.act_med, atac=100 * a.atac_acc, k3=a.kmer3, ll=a.app_ll, seed=a.seed))
    s = final[(final.ver == "s2d") & (final.lam == 0.05)]
    best2 = s[s.seed.isin(TUNE)].groupby("method").J_low.mean().idxmax()
    b = s[s.method == best2]
    co = lambda c: b[c + "@mdlm"].where(b[c + "@mdlm"].notna(), b[c])            # ưu tiên số đo bằng bộ lấy mẫu của DRAKES
    B = pd.DataFrame(dict(act=co("act_med"), atac=100 * co("atac_acc"), k3=co("kmer3"), ll=co("app_ll"), seed=b.seed))
    return {"SELF": A, "SELF2": B}, best, best2


def bars(ax, items, fmt, delta_note=None):
    """Biểu đồ cột: items = [(màu, giá trị, (min, max) hoặc None, in đậm?)]. Không trục y — mỗi cột có nhãn số."""
    n = len(items)
    vals = [it[1] for it in items]
    for i, (c, v, rng, bold) in enumerate(items):
        ax.bar(i, v, width=0.72, color=c, zorder=2)
        if rng is not None:
            ax.plot([i, i], rng, color=INK, lw=1.4, zorder=4)
        top = rng[1] if (rng is not None and v >= 0) else v
        bot = rng[0] if (rng is not None and v < 0) else v
        y = top if v >= 0 else bot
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


def lim(runs):
    return (float(runs.min()), float(runs.max()))


def fig_sosanh(final, ref, pub, out):
    S, best, best2 = selftm_points(final)
    pre_ll = float(pub.loc["Pretrained", "app_loglik_med"])
    metrics = [("act", "pred_activity_med", "Hoạt tính ↑", "{:.2f}", 0),
               ("atac", "atac_acc_pct", "ATAC-Acc (%) ↑", "{:.1f}", 0),
               ("k3", "kmer3_corr", "Giống DNA tự nhiên ↑", "{:.3f}", 0),
               ("ll", "app_loglik_med", "Độ tự nhiên so với gốc ↑", "{:+.0f}", pre_ll)]     # log-likelihood vẽ theo chênh lệch với mô hình gốc
    names = [("Mô hình gốc", GRAYC), ("DRAKES", C["DRAKES"]), ("SDPO", C["SDPO"]),
             ("SELF-TM, λ = 0.2", C["SELF"]), ("SELF-TM, λ = 0.05", C["SELF2"])]
    fig, ax = plt.subplots(1, 4, figsize=(16.5, 4.9))
    for a, (k, pk, ttl, fmt, base) in zip(ax, metrics):
        v = [float(pub.loc[x, pk]) - base for x in ("Pretrained", "DRAKES", "SDPO")]
        r = [None, None, None]
        for key in ("SELF", "SELF2"):
            runs = S[key][k] - base
            v.append(float(runs.mean()))
            r.append(lim(runs))
        lead = int(np.argmax(v[1:])) + 1                                           # dẫn đầu trong các phương pháp (không tính mô hình gốc)
        a.set_title(ttl, loc="left", pad=10)
        bars(a, [(names[i][1], v[i], r[i], i == lead) for i in range(5)], fmt)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c in names], labels=[n for n, _ in names], loc="upper center",
               ncol=5, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, 0.955), handlelength=1.2)
    fig.text(0.012, 0.975, "DNA — SELF-TM so với DRAKES và SDPO", fontsize=15, fontweight="bold", va="top")
    fig.text(0.012, 0.012, "Số in đậm = cao nhất. DRAKES, SDPO, mô hình gốc: số trong bài báo. SELF-TM: kết quả của mình; vạch mảnh = min–max các seed.",
             fontsize=9.5, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 0.86), w_pad=2)
    fig.savefig(os.path.join(out, "dna_sosanh.png"), dpi=150)
    plt.close(fig)
    return best, best2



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
    d = df[df.ver == "s2d"].copy()
    d["atac"] = 100 * d.atac_acc
    metrics = [("act_med", "Hoạt tính ↑", "độ mạnh của chuỗi (Pred-Activity)", 1.0, "#2a78d6", "{:.1f}"),
               ("atac", "ATAC-Acc ↑", "% chuỗi có độ mở cao", 1.0, "#eb6834", "{:.0f}"),
               ("kmer3", "Giống DNA tự nhiên ↑", "tương quan 3-mer với top 0,1%", 1.0, "#1baf7a", "{:.2f}"),
               ("KL_path", "Mức thay đổi ↓", "lệch mô hình gốc bao nhiêu (KL_path)", 1.0, "#eda100", "{:.0f}")]
    fig_selftm_knobs(d, metrics, "DNA — mỗi siêu tham số của SELF-TM ảnh hưởng thế nào tới chuỗi sinh ra",
                     "Cột = trung vị các lần chạy trong nhóm (đợt quét S2), đo sau 24 000 lần gọi reward (1/4 ngân sách). "
                     "Thang chiều cao dùng chung theo từng cột chỉ số. Các siêu tham số khác thay đổi đồng thời.", "dna_selftm.png", out)


def baseline_runs(final, kind):
    """RKL-PPO / WDCE chạy trong pipeline của mình: cấu hình tốt nhất trên seed 0–1, đo trên seed mới 2–4 (λ = 0,2)."""
    f = final[(final.kind == kind) & (final.lam == 0.2) & final.ver.isin(["d1", "d2"])]
    best = f[f.seed.isin(TUNE)].groupby("method").J_low.mean().idxmax()
    return final[(final.method == best) & (final.lam == 0.2) & final.seed.isin(FRESH)]


def fig_bang(final, pub, out):
    S, _, _ = selftm_points(final)
    order = ["Pretrained", "CG", "SMC", "TDS", "CFG", "D2-DPO", "VRPO", "DDPP-IS", "DRAKES", "diffu-GRPO", "SDPO"]
    pcols = [("pred_activity_med", "pred_activity_sd", "{:.2f}"), ("atac_acc_pct", "atac_acc_sd", "{:.1f}"), ("kmer3_corr", "kmer3_sd", "{:.3f}"),
             ("jaspar_corr", "jaspar_sd", "{:.3f}"), ("app_loglik_med", "app_loglik_sd", "{:.0f}"), ("entropy_med", "entropy_sd", "{:.0f}")]
    ours = []                                                                   # (nhãn, {cột: (giá trị, sd)})
    def mk(label, runs):
        m = {}
        for (pk, sk, _), k in zip(pcols, ["act", "atac", "k3", None, "ll", None]):
            m[pk] = (None, None) if k is None else (float(runs[k].mean()), float(runs[k].std(ddof=1)) if len(runs) > 1 else None)
        return label, m
    ours.append(mk("SELF-TM, λ = 0.2 (chốt trước)", S["SELF"]))
    ours.append(mk("SELF-TM, λ = 0.05 (quét S2)", S["SELF2"]))
    for kind, nm in (("ppo", "RKL-PPO *"), ("wdce", "WDCE *")):
        r = baseline_runs(final, kind)
        ours.append(mk(nm, pd.DataFrame(dict(act=r.act_med, atac=100 * r.atac_acc, k3=r.kmer3, ll=r.app_ll))))
    allv = [[float(pub.loc[m, pk]) for m in order] + [o[1][pk][0] for o in ours] for pk, _, _ in pcols]
    bold = best_flags(allv, [True] * 6)
    rows = [dict(section="Số trong bài báo (3 seed)")]
    for i, m in enumerate(order):
        rows.append(dict(label=m, cells=[cell(float(pub.loc[m, pk]), float(pub.loc[m, sk]), f) for pk, sk, f in pcols], bold=[bold[c][i] for c in range(6)]))
    rows.append(dict(section="Kết quả của mình"))
    for j, (lab, m) in enumerate(ours):
        i = len(order) + j
        rows.append(dict(label=lab, ours=True, cells=[cell(m[pk][0], m[pk][1], f) for pk, sk, f in pcols], bold=[bold[c][i] for c in range(6)]))
    heads = [("Pred-Activity ↑", "hoạt tính"), ("ATAC-Acc (%) ↑", "chuỗi \"mở\""), ("3-mer Corr ↑", "giống DNA tự nhiên"),
             ("JASPAR Corr ↑", "khớp motif TF"), ("App-Log-Lik ↑", "độ tự nhiên"), ("Entropy ↑", "độ đa dạng")]
    draw_table("DNA — bảng so sánh các phương pháp (như Bảng 1 của SDPO)", heads, rows, "dna_bang.png", out,
               "In đậm = tốt nhất mỗi cột (tính cả SELF-TM). Ngoặc = độ lệch chuẩn giữa các seed. \"—\" = chưa tính.\n"
               "* RKL-PPO, WDCE: mình chạy lại trong pipeline của mình (λ = 0.2, 3 seed mới). SELF-TM: giải thích hai dòng λ ở hình so sánh.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default=os.path.join(_HERE, "results"))
    ap.add_argument("--out", default=os.path.join(_HERE, "figures"))
    a = ap.parse_args()
    style()
    os.makedirs(a.out, exist_ok=True)
    df, final, ref, pub = load(a.results_dir)
    best, best2 = fig_sosanh(final, ref, pub, a.out)
    print("SELF-TM λ=0,2 (chốt trước):", best, "| SELF-TM λ=0,05 (S2):", best2)
    fig_selftm(df, a.out)
    fig_bang(final, pub, a.out)
    print("đã ghi 3 hình vào", a.out)


if __name__ == "__main__":
    main()
