import json
import os
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
CHARTS_DIR = OUT_DIR / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)
MPL_DIR = OUT_DIR / ".mplconfig"
MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR))

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

data = json.loads((OUT_DIR / "statistical_analysis.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.labelcolor": "#1E293B",
    "xtick.color": "#334155",
    "ytick.color": "#1E293B",
    "text.color": "#0F172A",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#F8FAFC",
    "savefig.facecolor": "#FFFFFF",
    "savefig.dpi": 300,
})

C_BILGE = "#0D9488"
C_BILGE_DARK = "#115E59"
C_BILGE_LIGHT = "#CCFBF1"
C_QWEN = "#4F46E5"
C_QWEN_DARK = "#3730A3"
C_QWEN_LIGHT = "#E0E7FF"
C_NEUTRAL = "#64748B"
C_GRID = "#E2E8F0"


def save_both(fig, stem: str):
    png_path = CHARTS_DIR / f"{stem}.png"
    svg_path = CHARTS_DIR / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.22)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print(f"Saved: {png_path.name} & {svg_path.name}")


benchmarks = data["benchmarks"]
b_map = {b["name"]: b for b in benchmarks}

# ==============================================================================
# CHART 1: Radar + 6-Benchmark & Averages Grouped Bar Chart (TR)
# ==============================================================================
radar_order = ["PIQA-TR", "Hellaswag-TR", "XCOPA-TR", "ARC-Challenge-TR", "TurkishMMLU", "GSM8K-TR"]

fig = plt.figure(figsize=(16.5, 7.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.38], wspace=0.28)

ax_radar = fig.add_subplot(gs[0], polar=True)
ax_radar.set_facecolor("#F8FAFC")
angles = np.linspace(0, 2 * np.pi, len(radar_order), endpoint=False).tolist()
angles_closed = angles + angles[:1]

vals_b = [b_map[k]["bilge"] for k in radar_order]
vals_q = [b_map[k]["qwen"] for k in radar_order]
vals_b_closed = vals_b + vals_b[:1]
vals_q_closed = vals_q + vals_q[:1]

ax_radar.set_theta_offset(np.pi / 2)
ax_radar.set_theta_direction(-1)

ax_radar.plot(angles_closed, vals_b_closed, color=C_BILGE, linewidth=2.5, marker="o", markersize=7, label="Bilge-9B-base")
ax_radar.fill(angles_closed, vals_b_closed, color=C_BILGE, alpha=0.18)

ax_radar.plot(angles_closed, vals_q_closed, color=C_QWEN, linewidth=2.5, marker="s", markersize=7, label="Qwen3-8B-Base")
ax_radar.fill(angles_closed, vals_q_closed, color=C_QWEN, alpha=0.16)

ax_radar.set_xticks(angles)
radar_labels = [
    "PIQA-TR\n(0-shot)",
    "Hellaswag-TR\n(0-shot)",
    "XCOPA-TR\n(5-shot)",
    "ARC-Challenge-TR\n(0-shot)",
    "TurkishMMLU\n(5-shot)",
    "GSM8K-TR\n(5-shot)",
]
ax_radar.set_xticklabels(radar_labels, fontsize=9.5, fontweight="bold")
ax_radar.tick_params(axis="x", pad=20)
ax_radar.set_ylim(25, 82)
ax_radar.set_yticks([35, 50, 65, 80])
ax_radar.set_yticklabels(["%35", "%50", "%65", "%80"], fontsize=8, color="#64748B")
ax_radar.grid(color="#CBD5E1", linestyle="--", linewidth=0.8)
ax_radar.spines["polar"].set_color("#CBD5E1")
ax_radar.set_title("Yetenek Profili (Radar Dağılımı)", fontsize=12.5, fontweight="bold", pad=28)

ax_bar = fig.add_subplot(gs[1])
bar_names = [
    "PIQA-TR\n(n=1838)",
    "Hellaswag-TR\n(n=1554)",
    "XCOPA-TR\n(n=500)",
    "ARC-Chal.\n(n=1172)",
    "GSM8K-TR\n(n=1319)",
    "TurkishMMLU\n(n=900)",
    "Makro Ort.\n(6 Test)",
    "Mikro Ort.\n(7283 Soru)",
]
bar_keys = ["PIQA-TR", "Hellaswag-TR", "XCOPA-TR", "ARC-Challenge-TR", "GSM8K-TR", "TurkishMMLU"]
b_scores = [b_map[k]["bilge"] for k in bar_keys] + [data["macro"]["bilge"], data["micro"]["bilge"]]
q_scores = [b_map[k]["qwen"] for k in bar_keys] + [data["macro"]["qwen"], data["micro"]["qwen"]]
b_ci = [1.96 * b_map[k]["se_bilge"] for k in bar_keys] + [1.96 * data["macro"]["se_bilge"], 1.96 * data["micro"]["se_bilge"]]
q_ci = [1.96 * b_map[k]["se_qwen"] for k in bar_keys] + [1.96 * data["macro"]["se_qwen"], 1.96 * data["micro"]["se_qwen"]]

x = np.arange(len(bar_names))
w = 0.36

ax_bar.axvspan(5.5, 7.6, color="#E2E8F0", alpha=0.45, zorder=0)
ax_bar.axvline(5.5, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=1)

rects1 = ax_bar.bar(
    x - w / 2, b_scores, w, yerr=b_ci, capsize=3.5,
    color=C_BILGE, edgecolor="white", linewidth=0.8,
    error_kw={"elinewidth": 1.1, "ecolor": "#0F172A"},
    label="BILGEM-AI/Bilge-9B-base", zorder=3
)
rects2 = ax_bar.bar(
    x + w / 2, q_scores, w, yerr=q_ci, capsize=3.5,
    color=C_QWEN, edgecolor="white", linewidth=0.8,
    error_kw={"elinewidth": 1.1, "ecolor": "#0F172A"},
    label="Qwen/Qwen3-8B-Base", zorder=3
)

for idx, (r1, r2) in enumerate(zip(rects1, rects2)):
    h1 = r1.get_height()
    h2 = r2.get_height()
    ax_bar.text(r1.get_x() + r1.get_width() / 2, h1 + b_ci[idx] + 0.9, f"{h1:.1f}",
                ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_BILGE_DARK)
    ax_bar.text(r2.get_x() + r2.get_width() / 2, h2 + q_ci[idx] + 0.9, f"{h2:.1f}",
                ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_QWEN_DARK)

ax_bar.set_xticks(x)
ax_bar.set_xticklabels(bar_names, fontsize=8.8, fontweight="bold")
ax_bar.set_ylabel("Başarı Skoru (%) ± %95 Güven Aralığı", fontsize=10.5, fontweight="bold")
ax_bar.set_ylim(30, 86)
ax_bar.grid(axis="y", color=C_GRID, linestyle="-", linewidth=0.8, zorder=0)
ax_bar.spines["top"].set_visible(False)
ax_bar.spines["right"].set_visible(False)
ax_bar.set_title("Benchmark Sonuçları ve %95 Güven Aralıkları", fontsize=12.5, fontweight="bold", pad=16)
ax_bar.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.5)

fig.suptitle(
    "Bağımsız Türkçe LLM Kıyaslaması: Bilge-9B-base vs. Qwen3-8B-Base (7.283 Soru, Tam Veri Seti)",
    fontsize=14.5, fontweight="bold", y=1.04
)
save_both(fig, "01_radar_ve_genel_kiyaslama")


# ==============================================================================
# CHART 2: Statistical Significance Forest Plot (Difference + 95% CI + p-values)
# ==============================================================================
forest_rows = [
    ("PIQA-TR (0-shot, n=1838)", b_map["PIQA-TR"]["diff_bilge_minus_qwen"], b_map["PIQA-TR"]["ci95_diff"], b_map["PIQA-TR"]["z"], b_map["PIQA-TR"]["p_raw"], "Anlamlı (p < 0.001)"),
    ("Hellaswag-TR (0-shot, n=1554)", b_map["Hellaswag-TR"]["diff_bilge_minus_qwen"], b_map["Hellaswag-TR"]["ci95_diff"], b_map["Hellaswag-TR"]["z"], b_map["Hellaswag-TR"]["p_raw"], "Anlamlı (p < 0.001)"),
    ("XCOPA-TR (5-shot, n=500)", b_map["XCOPA-TR"]["diff_bilge_minus_qwen"], b_map["XCOPA-TR"]["ci95_diff"], b_map["XCOPA-TR"]["z"], b_map["XCOPA-TR"]["p_raw"], "Eğilim / Sınırda (p = 0.129*)"),
    ("ARC-Challenge-TR (0-shot, n=1172)", b_map["ARC-Challenge-TR"]["diff_bilge_minus_qwen"], b_map["ARC-Challenge-TR"]["ci95_diff"], b_map["ARC-Challenge-TR"]["z"], b_map["ARC-Challenge-TR"]["p_raw"], "Başa Baş / Tie (p = 0.619)"),
    ("GSM8K-TR (5-shot, n=1319)", b_map["GSM8K-TR"]["diff_bilge_minus_qwen"], b_map["GSM8K-TR"]["ci95_diff"], b_map["GSM8K-TR"]["z"], b_map["GSM8K-TR"]["p_raw"], "Anlamlı (p < 0.001)"),
    ("TurkishMMLU (5-shot, n=900)", b_map["TurkishMMLU"]["diff_bilge_minus_qwen"], b_map["TurkishMMLU"]["ci95_diff"], b_map["TurkishMMLU"]["z"], b_map["TurkishMMLU"]["p_raw"], "Anlamlı (p < 0.001)"),
    ("Mikro Ortalama (7.283 Soru)", data["micro"]["diff_bilge_minus_qwen"], data["micro"]["ci95_diff"], data["micro"]["z"], data["micro"]["p_raw"], "Başa Baş / Tie (p = 0.808)"),
    ("Makro Ortalama (6 Test)", data["macro"]["diff_bilge_minus_qwen"], data["macro"]["ci95_diff"], data["macro"]["z"], data["macro"]["p_raw"], "Anlamlı Değil (p = 0.086)"),
]

fig, ax = plt.subplots(figsize=(13.5, 7.2))
y_pos = np.arange(len(forest_rows))[::-1]

ax.axvspan(0, 42, color=C_BILGE_LIGHT, alpha=0.22, zorder=0)
ax.axvspan(-26, 0, color=C_QWEN_LIGHT, alpha=0.26, zorder=0)
ax.axvline(0, color="#0F172A", linestyle="--", linewidth=1.3, zorder=2)
ax.axhline(1.5, color="#94A3B8", linestyle=":", linewidth=1.1, zorder=1)

for y, (label, diff, ci, z, pval, status) in zip(y_pos, forest_rows):
    is_sig = pval < 0.05
    if not is_sig:
        color = C_NEUTRAL
        marker = "D"
    elif diff > 0:
        color = C_BILGE
        marker = "o"
    else:
        color = C_QWEN
        marker = "s"

    ax.plot([ci[0], ci[1]], [y, y], color=color, linewidth=3.0, solid_capstyle="round", zorder=3)
    ax.scatter([diff], [y], color=color, s=85, marker=marker, edgecolors="white", linewidth=1.2, zorder=4)

    sign = "+" if diff > 0 else ""
    text_str = f"{sign}{diff:.2f} puan  [%95 GA: {ci[0]:+.2f}, {ci[1]:+.2f}]  |  z = {z:+.2f}  |  {status}"
    x_txt = max(ci[1], 0.4) + 0.8
    ax.text(x_txt, y, text_str, va="center", ha="left", fontsize=8.8,
            fontweight="bold" if is_sig else "normal", color="#0F172A")

ax.set_yticks(y_pos)
ax.set_yticklabels([r[0] for r in forest_rows], fontsize=9.8, fontweight="bold")
ax.set_xlim(-25, 41.5)
ax.set_ylim(-0.75, len(forest_rows) - 0.05)
ax.set_xlabel("Skor Farkı: Bilge-9B-base − Qwen3-8B-Base (Yüzde Puan)", fontsize=10.5, fontweight="bold")
ax.grid(axis="x", color=C_GRID, linestyle="-", linewidth=0.8, zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Place direction headers cleanly inside axes coordinates near top corners
ax.text(0.02, 0.965, "← Qwen3-8B-Base Üstün", transform=ax.transAxes,
        va="top", ha="left", fontsize=9.8, fontweight="bold", color=C_QWEN_DARK)
ax.text(0.98, 0.965, "Bilge-9B-base Üstün →", transform=ax.transAxes,
        va="top", ha="right", fontsize=9.8, fontweight="bold", color=C_BILGE_DARK)

legend_handles = [
    mpatches.Patch(color=C_BILGE, label="İstatistiksel Anlamlı Bilge-9B-base Üstünlüğü (p < 0.05)"),
    mpatches.Patch(color=C_QWEN, label="İstatistiksel Anlamlı Qwen3-8B-Base Üstünlüğü (p < 0.05)"),
    mpatches.Patch(color=C_NEUTRAL, label="İstatistiksel Olarak Başa Baş / Anlamlı Fark Yok (p >= 0.05)"),
]
ax.legend(handles=legend_handles, loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.6)

ax.set_title(
    "İstatistiksel Anlamlılık Analizi (Forest Plot): Farklar ve %95 Güven Aralıkları\n"
    "*Not: Konservatif bağımsız iki-oran z-testi uygulanmıştır; XCOPA-TR'de eşleştirilmiş soru korelasyonu rho >= 0.40 ise p < 0.05 olur.",
    fontsize=11.3, fontweight="bold", pad=14
)
save_both(fig, "02_istatistiksel_fark_orman_grafigi")


# ==============================================================================
# CHART 3: TurkishMMLU 9-Subject Dumbbell & Significance Breakdown
# ==============================================================================
subjects = data["turkish_mmlu_subjects"]
subjects_rev = list(reversed(subjects))

fig, ax = plt.subplots(figsize=(12.6, 6.9))
y_s = np.arange(len(subjects_rev))

for idx, s in enumerate(subjects_rev):
    b_val = s["bilge"]
    q_val = s["qwen"]
    p_raw = s["p_raw"]
    p_holm = s["p_holm"]
    line_col = C_QWEN if p_raw < 0.05 else "#94A3B8"
    line_style = "-" if p_raw < 0.05 else "--"

    ax.plot([b_val, q_val], [idx, idx], color=line_col, linestyle=line_style, linewidth=2.6, alpha=0.75, zorder=2)
    ax.scatter([b_val], [idx], color=C_BILGE, s=110, zorder=4, edgecolors="white", linewidth=1.2,
               label="Bilge-9B-base" if idx == len(subjects_rev) - 1 else "")
    ax.scatter([q_val], [idx], color=C_QWEN, s=110, marker="s", zorder=4, edgecolors="white", linewidth=1.2,
               label="Qwen3-8B-Base" if idx == len(subjects_rev) - 1 else "")

    ax.text(b_val - 1.3, idx, f"%{b_val:.0f}", va="center", ha="right", fontsize=9.2, fontweight="bold", color=C_BILGE_DARK)
    diff_q = s["diff_qwen_minus_bilge"]
    if p_holm < 0.05:
        sig_tag = f"+{diff_q:.0f} puan (p={p_raw:.4f}, Holm anlamlı)"
        tag_col = C_QWEN_DARK
    elif p_raw < 0.05:
        sig_tag = f"+{diff_q:.0f} puan (p={p_raw:.3f}, ham anlamlı*)"
        tag_col = C_QWEN_DARK
    elif p_raw < 0.10:
        sig_tag = f"+{diff_q:.0f} puan (p={p_raw:.3f}, sınırda eğilim)"
        tag_col = "#475569"
    else:
        sig_tag = f"+{diff_q:.0f} puan (p={p_raw:.3f}, başa baş)"
        tag_col = "#64748B"

    ax.text(q_val + 1.3, idx, f"%{q_val:.0f}   [{sig_tag}]", va="center", ha="left", fontsize=9.0, fontweight="bold", color=tag_col)

ax.set_yticks(y_s)
ax.set_yticklabels([f"{s['subject_tr']}\n({s['group']})" for s in subjects_rev], fontsize=9.2, fontweight="bold")
ax.set_xlim(18, 118)
ax.set_xlabel("Doğruluk Skoru — 5-Shot acc (%, Ders Başına N = 100 Soru)", fontsize=10.5, fontweight="bold")
ax.axvline(25, color="#CBD5E1", linestyle=":", linewidth=1.1)
ax.text(25.5, 0.12, "Rastgele Tahmin (%25)", fontsize=8.2, color="#64748B")
ax.grid(axis="x", color=C_GRID, linestyle="-", linewidth=0.8, zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.8)

ax.set_title(
    "TurkishMMLU Ders Bazlı Kırılım ve İstatistiksel Fark Analizi (Toplam 900 Soru)\n"
    "Fen ve Sosyal Bilimlerde Qwen3 Açık Ara Önde; Türk Dili ve Edebiyatı'nda Fark İstatistiksel Olarak Kapanıyor (+4 puan, p = 0.57)",
    fontsize=11.3, fontweight="bold", pad=14
)
save_both(fig, "03_turkish_mmlu_ders_kirilimi")


# ==============================================================================
# CHART 4: Domain Specialization & Normalization Sensitivity (2-Panel)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.3), gridspec_kw={"width_ratios": [1.12, 1.05], "wspace": 0.24})

cat_labels = [
    "Türkçe Sağduyu &\nDoğal Dil (4 Test)\n[5.064 Soru]",
    "Akademik Bilgi &\nMatematik (2 Test)\n[2.219 Soru]",
    "Tüm Veri Havuzu\nMikro Ortalama\n[7.283 Soru]",
]
cs = data["categories"]["commonsense_4_tests"]
ac = data["categories"]["academic_2_tests"]
mi = data["micro"]

cat_b = [cs["micro_bilge"], ac["micro_bilge"], mi["bilge"]]
cat_q = [cs["micro_qwen"], ac["micro_qwen"], mi["qwen"]]
cat_diffs = [
    f"Bilge +{cs['micro_diff']:.2f}\n(p < 0.0001)",
    f"Qwen3 +{abs(ac['micro_diff']):.2f}\n(p < 0.0001)",
    f"Fark {mi['diff_bilge_minus_qwen']:.2f}\n(p = 0.81, Başa Baş)",
]

xc = np.arange(len(cat_labels))
wc = 0.34
b1 = ax1.bar(xc - wc / 2, cat_b, wc, color=C_BILGE, edgecolor="white", label="Bilge-9B-base", zorder=3)
b2 = ax1.bar(xc + wc / 2, cat_q, wc, color=C_QWEN, edgecolor="white", label="Qwen3-8B-Base", zorder=3)

for i, (r1, r2) in enumerate(zip(b1, b2)):
    v1, v2 = r1.get_height(), r2.get_height()
    ax1.text(r1.get_x() + r1.get_width() / 2, v1 + 0.8, f"%{v1:.2f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_BILGE_DARK)
    ax1.text(r2.get_x() + r2.get_width() / 2, v2 + 0.8, f"%{v2:.2f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_QWEN_DARK)
    top_y = max(v1, v2) + 4.8
    badge_bg = C_BILGE_LIGHT if i == 0 else (C_QWEN_LIGHT if i == 1 else "#F1F5F9")
    badge_fg = C_BILGE_DARK if i == 0 else (C_QWEN_DARK if i == 1 else "#334155")
    ax1.text(
        xc[i], top_y, cat_diffs[i], ha="center", va="bottom", fontsize=8.6, fontweight="bold",
        color=badge_fg, bbox={"boxstyle": "round,pad=0.35", "facecolor": badge_bg, "edgecolor": "none"}
    )

ax1.set_xticks(xc)
ax1.set_xticklabels(cat_labels, fontsize=9.5, fontweight="bold")
ax1.set_ylim(40, 84)
ax1.set_ylabel("Soru Ağırlıklı Doğruluk — Mikro Ortalama (%)", fontsize=10, fontweight="bold")
ax1.grid(axis="y", color=C_GRID, zorder=0)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.2)
ax1.set_title("Kategori Bazlı Uzmanlaşma Ayrımı", fontsize=12, fontweight="bold", pad=14)

metric_items = [
    ("ARC-Chal.\n(acc)", 43.86, 42.75),
    ("ARC-Chal.\n(acc_norm)", 45.39, 44.37),
    ("Hellaswag\n(acc)", 59.20, 51.35),
    ("Hellaswag\n(acc_norm)", 66.67, 59.01),
    ("PIQA-TR\n(acc)", 71.33, 64.09),
    ("PIQA-TR\n(acc_norm)", 72.42, 63.33),
    ("GSM8K\n(strict)", 59.97, 73.16),
    ("GSM8K\n(flexible)", 59.97, 73.09),
]
xm = np.arange(len(metric_items))
wm = 0.35
mb = [m[1] for m in metric_items]
mq = [m[2] for m in metric_items]

rb = ax2.bar(xm - wm / 2, mb, wm, color=C_BILGE, alpha=0.92, edgecolor="white", label="Bilge-9B-base", zorder=3)
rq = ax2.bar(xm + wm / 2, mq, wm, color=C_QWEN, alpha=0.92, edgecolor="white", label="Qwen3-8B-Base", zorder=3)

for sep in [1.5, 3.5, 5.5]:
    ax2.axvline(sep, color="#CBD5E1", linestyle="--", linewidth=0.9, zorder=1)

for r1, r2 in zip(rb, rq):
    ax2.text(r1.get_x() + r1.get_width() / 2, r1.get_height() + 0.6, f"{r1.get_height():.1f}",
             ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_BILGE_DARK)
    ax2.text(r2.get_x() + r2.get_width() / 2, r2.get_height() + 0.6, f"{r2.get_height():.1f}",
             ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_QWEN_DARK)

ax2.set_xticks(xm)
ax2.set_xticklabels([m[0] for m in metric_items], fontsize=8.0, fontweight="bold")
ax2.set_ylim(35, 82)
ax2.set_ylabel("Skor (%)", fontsize=10, fontweight="bold")
ax2.grid(axis="y", color=C_GRID, zorder=0)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.set_title("Metrik Tutarlılığı (acc vs. acc_norm / strict vs. flexible)", fontsize=12, fontweight="bold", pad=14)

fig.suptitle("Alan Uzmanlaşması ve Metrik Hassasiyet Analizi", fontsize=14, fontweight="bold", y=1.03)
save_both(fig, "04_kategori_uzmanlasma_analizi")


# ==============================================================================
# CHART 5: English Summary Dashboard (for Hugging Face Community & GitHub)
# ==============================================================================
fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.5, 6.6), gridspec_kw={"width_ratios": [1.22, 1.05], "wspace": 0.36})

en_names = [
    "PIQA-TR\n(0-shot)",
    "Hellaswag\n(0-shot)",
    "XCOPA-TR\n(5-shot)",
    "ARC-Chal.\n(0-shot)",
    "GSM8K-TR\n(5-shot)",
    "TurkMMLU\n(5-shot)",
    "Macro Avg\n(6 Tasks)",
    "Micro Avg\n(7,283 Qs)",
]
ax_l.axvspan(5.5, 7.6, color="#E2E8F0", alpha=0.45, zorder=0)
ax_l.axvline(5.5, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=1)

re1 = ax_l.bar(x - w / 2, b_scores, w, yerr=b_ci, capsize=3.2, color=C_BILGE, edgecolor="white",
               error_kw={"elinewidth": 1.0, "ecolor": "#0F172A"}, label="BILGEM-AI/Bilge-9B-base", zorder=3)
re2 = ax_l.bar(x + w / 2, q_scores, w, yerr=q_ci, capsize=3.2, color=C_QWEN, edgecolor="white",
               error_kw={"elinewidth": 1.0, "ecolor": "#0F172A"}, label="Qwen/Qwen3-8B-Base", zorder=3)

for idx, (r1, r2) in enumerate(zip(re1, re2)):
    ax_l.text(r1.get_x() + r1.get_width() / 2, r1.get_height() + b_ci[idx] + 0.8, f"{r1.get_height():.1f}",
              ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BILGE_DARK)
    ax_l.text(r2.get_x() + r2.get_width() / 2, r2.get_height() + q_ci[idx] + 0.8, f"{r2.get_height():.1f}",
              ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_QWEN_DARK)

ax_l.set_xticks(x)
ax_l.set_xticklabels(en_names, fontsize=8.4, fontweight="bold")
ax_l.set_ylim(30, 86)
ax_l.set_ylabel("Score (%) ± 95% Confidence Interval", fontsize=10, fontweight="bold")
ax_l.grid(axis="y", color=C_GRID, zorder=0)
ax_l.spines["top"].set_visible(False)
ax_l.spines["right"].set_visible(False)
ax_l.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.0)
ax_l.set_title("Benchmark Scores Across 7,283 Full-Dataset Questions", fontsize=12, fontweight="bold", pad=14)

en_forest = [
    ("PIQA-TR (n=1838)", b_map["PIQA-TR"]["diff_bilge_minus_qwen"], b_map["PIQA-TR"]["ci95_diff"], b_map["PIQA-TR"]["p_raw"], "p < 0.001 ***"),
    ("Hellaswag-TR (n=1554)", b_map["Hellaswag-TR"]["diff_bilge_minus_qwen"], b_map["Hellaswag-TR"]["ci95_diff"], b_map["Hellaswag-TR"]["p_raw"], "p < 0.001 ***"),
    ("XCOPA-TR (n=500)", b_map["XCOPA-TR"]["diff_bilge_minus_qwen"], b_map["XCOPA-TR"]["ci95_diff"], b_map["XCOPA-TR"]["p_raw"], "p = 0.129 (ns*)"),
    ("ARC-Challenge-TR (n=1172)", b_map["ARC-Challenge-TR"]["diff_bilge_minus_qwen"], b_map["ARC-Challenge-TR"]["ci95_diff"], b_map["ARC-Challenge-TR"]["p_raw"], "p = 0.619 (tie)"),
    ("GSM8K-TR (n=1319)", b_map["GSM8K-TR"]["diff_bilge_minus_qwen"], b_map["GSM8K-TR"]["ci95_diff"], b_map["GSM8K-TR"]["p_raw"], "p < 0.001 ***"),
    ("TurkishMMLU (n=900)", b_map["TurkishMMLU"]["diff_bilge_minus_qwen"], b_map["TurkishMMLU"]["ci95_diff"], b_map["TurkishMMLU"]["p_raw"], "p < 0.001 ***"),
    ("Micro Avg (7,283 Qs)", data["micro"]["diff_bilge_minus_qwen"], data["micro"]["ci95_diff"], data["micro"]["p_raw"], "p = 0.808 (tie)"),
    ("Macro Avg (6 Tasks)", data["macro"]["diff_bilge_minus_qwen"], data["macro"]["ci95_diff"], data["macro"]["p_raw"], "p = 0.086 (ns)"),
]
ye = np.arange(len(en_forest))[::-1]
ax_r.axvspan(0, 29, color=C_BILGE_LIGHT, alpha=0.22, zorder=0)
ax_r.axvspan(-25, 0, color=C_QWEN_LIGHT, alpha=0.26, zorder=0)
ax_r.axvline(0, color="#0F172A", linestyle="--", linewidth=1.2, zorder=2)
ax_r.axhline(1.5, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)

for y, (lbl, diff, ci, pval, tag) in zip(ye, en_forest):
    sig = pval < 0.05
    col = C_NEUTRAL if not sig else (C_BILGE if diff > 0 else C_QWEN)
    mk = "D" if not sig else ("o" if diff > 0 else "s")
    ax_r.plot([ci[0], ci[1]], [y, y], color=col, linewidth=2.8, zorder=3)
    ax_r.scatter([diff], [y], color=col, s=75, marker=mk, edgecolors="white", linewidth=1.1, zorder=4)
    ax_r.text(max(ci[1], 0.5) + 0.8, y, f"{diff:+.2f} pp  ({tag})", va="center", ha="left",
              fontsize=8.4, fontweight="bold" if sig else "normal")

ax_r.set_yticks(ye)
ax_r.set_yticklabels([r[0] for r in en_forest], fontsize=9.0, fontweight="bold")
ax_r.set_xlim(-24.5, 28.5)
ax_r.set_ylim(-0.75, len(en_forest) - 0.05)
ax_r.set_xlabel("Score Difference: Bilge-9B-base − Qwen3-8B-Base (pp, 95% CI)", fontsize=9.8, fontweight="bold")
ax_r.grid(axis="x", color=C_GRID, zorder=0)
ax_r.spines["top"].set_visible(False)
ax_r.spines["right"].set_visible(False)
ax_r.text(0.03, 0.965, "← Qwen3 Leads", transform=ax_r.transAxes, va="top", ha="left", fontsize=9.2, fontweight="bold", color=C_QWEN_DARK)
ax_r.text(0.97, 0.965, "Bilge Leads →", transform=ax_r.transAxes, va="top", ha="right", fontsize=9.2, fontweight="bold", color=C_BILGE_DARK)
ax_r.set_title("Statistical Significance (95% CI & Two-Tailed z-Test)", fontsize=12, fontweight="bold", pad=14)

fig.suptitle("Independent Turkish LLM Benchmark: BILGEM-AI/Bilge-9B-base vs. Qwen/Qwen3-8B-Base (bfloat16, limit=None)",
             fontsize=13.8, fontweight="bold", y=1.04)
save_both(fig, "05_en_benchmark_overview")
