"""Trực quan hoá KẾT QUẢ benchmark DNA — 3 hình:

     dna_selftm.png  Ảnh hưởng của từng siêu tham số của SELF-TM (λ, α, ε, temper, buf, n_sub, lr) lên các chỉ số (đợt quét S2)
     dna_sosanh.png  Biểu đồ cột so sánh SELF-TM với DRAKES và SDPO (4 thước đo SELF-TM đã tính)
     dna_tatca.png   Biểu đồ cột so sánh toàn bộ phương pháp của Bảng 1 SDPO (11 phương pháp trong bài báo + SELF-TM + RKL-PPO, WDCE mình chạy)

   Nguồn số liệu
     - SELF-TM: selftm_dna/results/results.csv (kết quả đã chạy, bản gộp D1 + D2 + đợt quét S2).
     - DRAKES, SDPO, mô hình gốc: selftm_dna/results/published_baselines.csv — số CÔNG BỐ trong bài báo, trung bình 3 seed:
       SDPO (arXiv 2507.04832) Bảng 1; DRAKES (arXiv 2410.13643) Bảng 1 (trùng số DRAKES trong bảng của SDPO).
   Hai điểm SELF-TM trong hình dna_tatca.png:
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


def fig_tatca(final, pub, out):
    S, _, _ = selftm_points(final)
    order = ["Pretrained", "CG", "SMC", "TDS", "CFG", "D2-DPO", "VRPO", "DDPP-IS", "DRAKES", "diffu-GRPO", "SDPO"]
    pre_ll = float(pub.loc["Pretrained", "app_loglik_med"])
    keys = [("pred_activity_med", "act"), ("atac_acc_pct", "atac"), ("kmer3_corr", "k3"), ("jaspar_corr", None), ("app_loglik_med", "ll"), ("entropy_med", None)]
    def mine(runs):
        return {pk: (None if k is None else float(runs[k].mean())) for pk, k in keys}
    ours = [("SELF-TM, λ = 0.2", mine(S["SELF"]), C["SELF"], None), ("SELF-TM, λ = 0.05", mine(S["SELF2"]), C["SELF2"], None)]
    for kind, nm in (("ppo", "RKL-PPO *"), ("wdce", "WDCE *")):
        r = baseline_runs(final, kind)
        ours.append((nm, mine(pd.DataFrame(dict(act=r.act_med, atac=100 * r.atac_acc, k3=r.kmer3, ll=r.app_ll))), "#cfcec8", "///"))
    own = {"DRAKES": C["DRAKES"], "SDPO": C["SDPO"], "Pretrained": GRAYC}
    rows = [dict(label=m, color=own.get(m, "#cfcec8")) for m in order] + [dict(label=l, color=c, hatch=h, ours=True) for l, _, c, h in ours]
    def vals(pk, base=0.0):
        return [float(pub.loc[m, pk]) - base for m in order] + [None if o[1][pk] is None else o[1][pk] - base for o in ours]
    panels = [dict(title="Hoạt tính ↑", vals=vals("pred_activity_med"), fmt="{:.2f}", higher=True),
              dict(title="ATAC-Acc (%) ↑", vals=vals("atac_acc_pct"), fmt="{:.1f}", higher=True),
              dict(title="Giống DNA tự nhiên (3-mer) ↑", vals=vals("kmer3_corr"), fmt="{:.3f}", higher=True),
              dict(title="Khớp motif yếu tố phiên mã (JASPAR) ↑", vals=vals("jaspar_corr"), fmt="{:.3f}", higher=True),
              dict(title="Độ tự nhiên so với gốc (log-lik) ↑", vals=vals("app_loglik_med", pre_ll), fmt="{:+.0f}", higher=True),
              dict(title="Độ đa dạng (Entropy) ↑", vals=vals("entropy_med"), fmt="{:.0f}", higher=True)]
    hbars("DNA — so sánh toàn bộ phương pháp", panels, rows, "dna_tatca.png", out,
          "Số in đậm = tốt nhất mỗi thước đo. Bài báo: 3 seed. SELF-TM: kết quả của mình. * (gạch chéo) = mình chạy lại trong pipeline của mình (λ = 0.2, 3 seed mới). \"—\" = chưa tính.",
          [("SELF-TM (λ = 0.2)", C["SELF"]), ("SELF-TM (λ = 0.05)", C["SELF2"]), ("DRAKES", C["DRAKES"]), ("SDPO", C["SDPO"]), ("phương pháp khác", "#cfcec8")])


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


def fig_sosanh(final, pub, out):
    """So sánh trực tiếp SELF-TM với DRAKES và SDPO (số công bố, trung bình 3 seed) trên 4 thước đo mà SELF-TM đã tính."""
    S, _, _ = selftm_points(final)
    pre_ll = float(pub.loc["Pretrained", "app_loglik_med"])
    me = {k: {"act": float(S[k].act.mean()), "atac": float(S[k].atac.mean()), "k3": float(S[k].k3.mean()), "ll": float(S[k].ll.mean())}
          for k in ("SELF", "SELF2")}
    bars = [dict(label="DRAKES", color=C["DRAKES"]), dict(label="SDPO", color=C["SDPO"]),
            dict(label="SELF-TM\nλ = 0,2", color=C["SELF"], ours=True), dict(label="SELF-TM\nλ = 0,05", color=C["SELF2"], ours=True)]
    def vals(pk, k, base=0.0):
        return [float(pub.loc["DRAKES", pk]) - base, float(pub.loc["SDPO", pk]) - base, me["SELF"][k] - base, me["SELF2"][k] - base]
    panels = [dict(title="Hoạt tính ↑", vals=vals("pred_activity_med", "act"), fmt="{:.2f}", higher=True),
              dict(title="ATAC-Acc (%) ↑", vals=vals("atac_acc_pct", "atac"), fmt="{:.1f}", higher=True),
              dict(title="Giống DNA tự nhiên (3-mer) ↑", vals=vals("kmer3_corr", "k3"), fmt="{:.3f}", higher=True),
              dict(title="Độ tự nhiên so với gốc (log-lik) ↑", vals=vals("app_loglik_med", "ll", pre_ll), fmt="{:+.0f}", higher=True)]
    vbars("DNA — SELF-TM so với DRAKES và SDPO", panels, bars, "dna_sosanh.png", out,
          "Số in đậm = tốt nhất mỗi thước đo. DRAKES, SDPO: số công bố (3 seed). SELF-TM: λ = 0,2 là cấu hình chốt trước (3 seed mới); "
          "λ = 0,05 là cấu hình tốt nhất đợt quét S2 (seed 0–1). SELF-TM chưa tính JASPAR và Entropy.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default=os.path.join(_HERE, "results"))
    ap.add_argument("--out", default=os.path.join(_HERE, "figures"))
    a = ap.parse_args()
    style()
    os.makedirs(a.out, exist_ok=True)
    df, final, ref, pub = load(a.results_dir)
    _, best, best2 = selftm_points(final)
    print("SELF-TM λ=0,2 (chốt trước):", best, "| SELF-TM λ=0,05 (S2):", best2)
    fig_selftm(df, a.out)
    fig_tatca(final, pub, a.out)
    fig_sosanh(final, pub, a.out)
    print("đã ghi 3 hình vào", a.out)


if __name__ == "__main__":
    main()
