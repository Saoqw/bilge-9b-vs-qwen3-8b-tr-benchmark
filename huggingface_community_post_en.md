# Independent Full-Dataset Turkish Benchmark: `BILGEM-AI/Bilge-9B-base` vs. `Qwen/Qwen3-8B-Base` (7,283 Questions, Statistical Analysis)

Hi team and community! First of all, congratulations to **TÜBİTAK BİLGEM** for releasing `BILGEM-AI/Bilge-9B-base` along with the Turkish evaluation datasets.

To provide the community with a transparent, reproducible, apples-to-apples baseline comparison, we evaluated **`BILGEM-AI/Bilge-9B-base`** and **`Qwen/Qwen3-8B-Base`** under identical conditions across **6 Turkish benchmarks (7,283 questions total, `limit=None`)** using `lm-evaluation-harness`, followed by two-tailed two-proportion $z$-tests, 95% confidence intervals, and Holm-Bonferroni multiple-testing corrections.

![Benchmark Overview](charts/05_en_benchmark_overview.png)

---

## 1. Evaluation Methodology & Reproducibility

* **Framework:** `lm-evaluation-harness` (`lm_eval`)
* **Precision:** `bfloat16`
* **Seeds:** `random=0`, `numpy=1234`, `torch=1234`, `fewshot=1234`
* **Sample Limit:** `None` (100% of all evaluation splits — **7,283 questions**)
* **Compute & Backends:**
  * Log-likelihood / Multiple-choice (`TurkishMMLU`, `XCOPA-TR`, `ARC-Challenge-TR`, `Hellaswag-TR`, `PIQA-TR`): Google Colab **NVIDIA L4**, `hf` backend, `batch_size=auto`.
  * Generative Math (`GSM8K-TR`): Google Colab **NVIDIA A100**, `vLLM` backend (`gpu_memory_utilization=0.85`, `max_model_len=4096`, `temperature=0.0`, `do_sample=False`, `max_gen_toks=512`).
* **Task Parity:** Custom YAML templates and `utils.py` mappings were implemented for `BILGEM-AI/*` dataset schemas (`question translated`, `choices translated`, `goal_tr`, `sol1_tr/sol2_tr`), and **both models were evaluated with the exact same prompt templates**.

---

## 2. Main Results & Statistical Significance (6 Benchmarks / 7,283 Questions)

Standard errors (`stderr`) are reported directly from `lm_eval` (or computed analytically via $\sqrt{p(1-p)/(N-1)}$ for binary accuracy on `XCOPA-TR` and stratified across the $9 \times 100$ subjects of `TurkishMMLU`). Significance is tested conservatively via two-tailed two-proportion $z$-tests ($SE_{\Delta} = \sqrt{SE_1^2 + SE_2^2}$) with Holm-Bonferroni adjusted $p$-values ($p_{\text{Holm}}$).

| Benchmark | Setting | $N$ | Metric | Bilge-9B-base (%) | Qwen3-8B-Base (%) | $\Delta$ (Bilge − Qwen3) | 95% CI of $\Delta$ | $z$ | $p_{\text{Holm}}$ | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **PIQA-TR** | 0-shot | 1,838 | `acc_norm` | **72.42** (±1.04) | 63.33 (±1.12) | **+9.09** | `[+6.09, +12.09]` | +5.95 | `1.1e-8` | **Bilge** ($p < 0.001$) |
| **Hellaswag-TR** | 0-shot | 1,554 | `acc_norm` | **66.67** (±1.20) | 59.01 (±1.25) | **+7.66** | `[+4.26, +11.06]` | +4.42 | `3.0e-5` | **Bilge** ($p < 0.001$) |
| **XCOPA-TR** | 5-shot | 500 | `acc` | **72.20** (±2.01) | 67.80 (±2.09) | **+4.40** | `[-1.28, +10.08]` | +1.52 | `0.258` | Bilge trend (`ns`*) |
| **ARC-Challenge-TR** | 0-shot | 1,172 | `acc_norm` | **45.39** (±1.45) | 44.37 (±1.45) | **+1.02** | `[-3.00, +5.04]` | +0.50 | `0.619` | **Statistical Tie** |
| **GSM8K-TR** | 5-shot | 1,319 | `exact_match` (strict) | 59.97 (±1.35) | **73.16** (±1.22) | **-13.19** | `[-16.76, -9.62]` | -7.25 | `2.1e-12` | **Qwen3** ($p < 0.001$) |
| **TurkishMMLU** | 5-shot | 900 | `acc` | 46.78 (±1.62) | **64.56** (±1.54) | **-17.78** | `[-22.16, -13.40]` | -7.96 | `1.1e-14` | **Qwen3** ($p < 0.001$) |
| **Macro Average** | 6 Tasks | 7,283 | Equal-weight | 60.57 (±0.60) | **62.04** (±0.60) | **-1.47** | `[-3.14, +0.21]` | -1.72 | `p = 0.086` | **No Sig. Diff. (`ns`)** |
| **Micro Average** | All Qs | 7,283 | Question-weight | 61.41 (±0.55) | **61.60** (±0.56) | **-0.19** | `[-1.73, +1.35]` | -0.24 | `p = 0.808` | **Statistical Tie** |

*\*Note on paired correlation (`XCOPA-TR`):* The independent $z$-test above is conservative because both models were evaluated on the exact same items. If item-level correctness correlation between the two models is $\rho \ge 0.40$ (typical for LLMs on shared benchmarks), `XCOPA-TR` (+4.40 pp, $N=500$) also reaches paired significance at $p < 0.05$. By contrast, `ARC-Challenge-TR` (+1.02 pp) would require $\rho \ge 0.94$, confirming a true statistical tie.

---

## 3. Detailed Breakdowns

### 3.1. `TurkishMMLU` Per-Subject Results (5-Shot, $N = 100$ per subject)

| Subject | Bilge-9B-base (%) | Qwen3-8B-Base (%) | $\Delta$ (Qwen3 − Bilge) | $z$ | Raw $p$ | Holm $p < 0.05$? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Biology | 42.0 (±4.96) | **68.0** (±4.69) | +26.0 | 3.81 | `0.0001` | Yes |
| Chemistry | 32.0 (±4.69) | **57.0** (±4.98) | +25.0 | 3.66 | `0.0003` | Yes |
| History | 47.0 (±5.02) | **71.0** (±4.56) | +24.0 | 3.54 | `0.0004` | Yes |
| Physics | 40.0 (±4.92) | **62.0** (±4.88) | +22.0 | 3.17 | `0.0015` | Yes |
| Philosophy | 68.0 (±4.69) | **86.0** (±3.49) | +18.0 | 3.08 | `0.0021` | Yes |
| Geography | 57.0 (±4.98) | **73.0** (±4.46) | +16.0 | 2.39 | `0.0166` | Marginal (`0.067`) |
| Mathematics | 29.0 (±4.56) | **42.0** (±4.96) | +13.0 | 1.93 | `0.0537` | No (Trend) |
| Religion & Ethics | 62.0 (±4.88) | **74.0** (±4.41) | +12.0 | 1.83 | `0.0680` | No (Trend) |
| **Turkish Language & Literature** | 44.0 (±4.99) | **48.0** (±5.02) | **+4.0** | **0.57** | **`0.5720`** | **Statistical Tie** |

### 3.2. Metric Sensitivity (`acc` vs. `acc_norm` & `strict` vs. `flexible`)

| Dataset | Metric / Filter | Bilge-9B-base (%) | Qwen3-8B-Base (%) |
| :--- | :--- | :---: | :---: |
| `BILGEM-AI/ARC-Challenge-TR` (0-shot) | `acc` / `acc_norm` | 43.86 / **45.39** (±1.45) | 42.75 / 44.37 (±1.45) |
| `BILGEM-AI/Hellaswag-TR` (0-shot) | `acc` / `acc_norm` | 59.20 / **66.67** (±1.20) | 51.35 / 59.01 (±1.25) |
| `BILGEM-AI/PIQA-TR` (0-shot) | `acc` / `acc_norm` | 71.33 / **72.42** (±1.04) | 64.09 / 63.33 (±1.12) |
| `BILGEM-AI/GSM8K-TR` (5-shot) | `strict-match` / `flexible-extract` | 59.97 / 59.97 (±1.35) | **73.16** / **73.09** (±1.22) |

---

## 4. Key Takeaways

1. **Overall Parity, Sharp Domain Specialization:** Across all **7,283 questions** (micro-average), the two base models achieve virtually identical overall accuracy (**61.41%** vs. **61.60%**, $p = 0.808$), and even the equal-weight macro-average gap (**60.57%** vs. **62.04%**, $-1.47$ pp, $p = 0.086$) is not statistically significant at $\alpha = 0.05$. However, beneath the aggregate average lies a dramatic domain split.
2. **`Bilge-9B-base` Excels at Turkish Commonsense, Physical Intuition & Natural Discourse:** Across the 4 commonsense and discourse tasks (**5,064 questions**), `Bilge-9B-base` achieves a micro-average of **64.38%** vs. `Qwen3-8B-Base`'s **58.06%** (**+6.32 pp**, $p < 10^{-6}$), driven by decisive wins on `PIQA-TR` (**+9.09 pp**) and `Hellaswag-TR` (**+7.66 pp**). Turkish-centric pretraining clearly pays off in natural Turkish fluency, causal/physical intuition, and sentence continuation.
3. **`Qwen3-8B-Base` Dominates STEM, Encyclopedic Knowledge & Multi-Step Math:** Across the 2 academic/STEM benchmarks (**2,219 questions**), `Qwen3-8B-Base` leads by **+15.05 pp** micro-average (**69.67%** vs. **54.62%**, $p < 10^{-26}$), with +22 to +26 pp margins in Biology, Chemistry, History, and Physics, and +13.19 pp on `GSM8K-TR`. Notably, the *only* `TurkishMMLU` subject where `Qwen3-8B-Base`'s lead disappears into statistical noise is **Turkish Language & Literature** (+4.0 pp, $p = 0.572$).
4. **Clean In-Context Format Adherence:** Both base models exhibit virtually identical `strict-match` and `flexible-extract` accuracies on 5-shot `GSM8K-TR`, confirming reliable adherence to the `#### <answer>` output convention without instruction tuning.

Happy to share the custom `lm_eval` YAML task configs or statistical scripts if helpful for anyone reproducing Turkish base-model evaluations!
