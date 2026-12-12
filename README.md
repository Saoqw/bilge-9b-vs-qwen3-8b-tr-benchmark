# Turkish LLM Base Benchmark: `BILGEM-AI/Bilge-9B-base` vs `Qwen/Qwen3-8B-Base`

Independent, full-dataset (`limit=None`, **7,283 questions**) evaluation, statistical significance testing, and visualization suite comparing TÜBİTAK BİLGEM's **`BILGEM-AI/Bilge-9B-base`** and **`Qwen/Qwen3-8B-Base`** via `lm-evaluation-harness` (`bfloat16`).

![Benchmark Overview (EN)](charts/05_en_benchmark_overview.png)

---

## Repository Structure / Dosya Yapısı

* [`analyze_stats.py`](analyze_stats.py) — Reproducible statistical significance script (two-tailed $z$-tests, 95% CIs, Holm-Bonferroni correction, Cohen's $h$, paired correlation thresholds $\rho_{\min}$, macro vs. micro averages).
* [`statistical_analysis.json`](statistical_analysis.json) — Complete machine-readable statistical outputs.
* [`generate_charts.py`](generate_charts.py) — Matplotlib visualization generator (`300 DPI PNG` + vector `SVG`).
* [`charts/`](charts/) — High-resolution Turkish & English benchmark figures:
  * `01_radar_ve_genel_kiyaslama.{png,svg}` — Radar capability polygon & 95% CI grouped bar chart.
  * `02_istatistiksel_fark_orman_grafigi.{png,svg}` — Forest plot of score differences & 95% CIs.
  * `03_turkish_mmlu_ders_kirilimi.{png,svg}` — `TurkishMMLU` 9-subject dumbbell & significance breakdown.
  * `04_kategori_uzmanlasma_analizi.{png,svg}` — Commonsense vs. Academic/STEM split & `acc`/`acc_norm` sensitivity.
  * `05_en_benchmark_overview.{png,svg}` — English summary dashboard for Hugging Face Community & international posts.
* [`huggingface_community_post_en.md`](huggingface_community_post_en.md) — Ready-to-post English technical write-up for Hugging Face Community.
* [`huggingface_community_post_tr.md`](huggingface_community_post_tr.md) — Ready-to-post Turkish technical write-up.

---

## Quick Summary / Özet Bulgular

| Aggregation / Benchmark | Questions ($N$) | `Bilge-9B-base` (%) | `Qwen3-8B-Base` (%) | $\Delta$ (Bilge − Qwen3) | Two-Tailed $p$ | Statistical Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Turkish Commonsense & Discourse (4 Tasks)** | 5,064 | **64.38** (micro) | 58.06 (micro) | **+6.32** | `< 0.0001` | **Bilge-9B-base leads significantly** |
| **Academic Knowledge & Math (2 Tasks)** | 2,219 | 54.62 (micro) | **69.67** (micro) | **-15.05** | `< 0.0001` | **Qwen3-8B-Base leads significantly** |
| **Macro Average (6 Tasks, Equal Weight)** | 7,283 | 60.57 (±0.60) | **62.04** (±0.60) | -1.47 | `0.0859` | **Not significant at $\alpha = 0.05$** |
| **Micro Average (All Questions Weighted)** | 7,283 | 61.41 (±0.55) | **61.60** (±0.56) | -0.19 | `0.8079` | **Statistical Tie (~14 questions apart)** |

## Reproducing Analysis & Figures

```bash
python analyze_stats.py
python generate_charts.py
```
