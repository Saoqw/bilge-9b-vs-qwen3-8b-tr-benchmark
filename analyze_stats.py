import json
import math
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)


def lm_eval_se(p_pct: float, n: int) -> float:
    """lm-evaluation-harness binary stderr in percentage points: 100 * sqrt(p*(1-p)/(n-1))."""
    p = p_pct / 100.0
    return 100.0 * math.sqrt(p * (1.0 - p) / (n - 1))


def norm_p_two_tailed(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def cohens_h(p1_pct: float, p2_pct: float) -> float:
    """Cohen's h = 2*arcsin(sqrt(p1)) - 2*arcsin(sqrt(p2)), signed (p1 - p2)."""
    p1 = p1_pct / 100.0
    p2 = p2_pct / 100.0
    return 2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p2))


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


# 1. Six primary benchmarks
# Using reported stderr where explicitly provided in Section 3.2; analytical lm_eval stderr otherwise
benchmarks = [
    {
        "name": "TurkishMMLU",
        "category": "Akademik & STEM",
        "shots": "5-shot",
        "n": 900,
        "metric": "acc",
        "bilge": 46.78,
        "qwen": 64.56,
        "se_bilge": None,  # computed from stratified 9x100 subjects below
        "se_qwen": None,
        "se_source": "stratified_9x100",
    },
    {
        "name": "GSM8K-TR",
        "category": "Akademik & STEM",
        "shots": "5-shot",
        "n": 1319,
        "metric": "exact_match (strict)",
        "bilge": 59.97,
        "qwen": 73.16,
        "se_bilge": 1.35,
        "se_qwen": 1.22,
        "se_source": "reported",
    },
    {
        "name": "XCOPA-TR",
        "category": "Türkçe Sağduyu & Doğal Dil",
        "shots": "5-shot",
        "n": 500,
        "metric": "acc",
        "bilge": 72.20,
        "qwen": 67.80,
        "se_bilge": lm_eval_se(72.20, 500),
        "se_qwen": lm_eval_se(67.80, 500),
        "se_source": "analytical_exact (N=500)",
    },
    {
        "name": "ARC-Challenge-TR",
        "category": "Türkçe Sağduyu & Doğal Dil",
        "shots": "0-shot",
        "n": 1172,
        "metric": "acc_norm",
        "bilge": 45.39,
        "qwen": 44.37,
        "se_bilge": 1.45,
        "se_qwen": 1.45,
        "se_source": "reported",
    },
    {
        "name": "Hellaswag-TR",
        "category": "Türkçe Sağduyu & Doğal Dil",
        "shots": "0-shot",
        "n": 1554,
        "metric": "acc_norm",
        "bilge": 66.67,
        "qwen": 59.01,
        "se_bilge": 1.20,
        "se_qwen": 1.25,
        "se_source": "reported",
    },
    {
        "name": "PIQA-TR",
        "category": "Türkçe Sağduyu & Doğal Dil",
        "shots": "0-shot",
        "n": 1838,
        "metric": "acc_norm",
        "bilge": 72.42,
        "qwen": 63.33,
        "se_bilge": 1.04,
        "se_qwen": 1.12,
        "se_source": "reported",
    },
]

# TurkishMMLU 9 subjects (N=100 per subject, total N=900)
mmlu_subjects = [
    ("Biyoloji", "biology", "Fen Bilimleri (STEM)", 42.0, 68.0, 4.69),
    ("Kimya", "chemistry", "Fen Bilimleri (STEM)", 32.0, 57.0, 4.98),
    ("Tarih", "history", "Sosyal & Beşeri Bilimler", 47.0, 71.0, 4.56),
    ("Fizik", "physics", "Fen Bilimleri (STEM)", 40.0, 62.0, 4.88),
    ("Felsefe", "philosophy", "Sosyal & Beşeri Bilimler", 68.0, 86.0, 3.49),
    ("Coğrafya", "geography", "Sosyal & Beşeri Bilimler", 57.0, 73.0, 4.46),
    ("Matematik", "mathematics", "Fen Bilimleri (STEM)", 29.0, 42.0, 4.96),
    ("Din Kültürü ve Ahlak Bilgisi", "religion_and_ethics", "Sosyal & Beşeri Bilimler", 62.0, 74.0, 4.41),
    ("Türk Dili ve Edebiyatı", "turkish_language_and_literature", "Dil & Edebiyat", 44.0, 48.0, 5.02),
]

mmlu_results = []
for tr_name, en_key, group, bilge_s, qwen_s, qwen_rep_se in mmlu_subjects:
    se_b = lm_eval_se(bilge_s, 100)
    se_q_calc = lm_eval_se(qwen_s, 100)
    diff_b_minus_q = bilge_s - qwen_s
    diff_q_minus_b = qwen_s - bilge_s
    se_diff = math.sqrt(se_b**2 + qwen_rep_se**2)
    z = diff_b_minus_q / se_diff
    p_val = norm_p_two_tailed(z)
    h = cohens_h(bilge_s, qwen_s)
    mmlu_results.append({
        "subject_tr": tr_name,
        "subject_en": en_key,
        "group": group,
        "n": 100,
        "bilge": bilge_s,
        "se_bilge": round(se_b, 2),
        "qwen": qwen_s,
        "se_qwen_reported": qwen_rep_se,
        "se_qwen_calc": round(se_q_calc, 2),
        "diff_bilge_minus_qwen": round(diff_b_minus_q, 2),
        "diff_qwen_minus_bilge": round(diff_q_minus_b, 2),
        "se_diff": round(se_diff, 2),
        "ci95_low_qwen_lead": round(diff_q_minus_b - 1.96 * se_diff, 2),
        "ci95_high_qwen_lead": round(diff_q_minus_b + 1.96 * se_diff, 2),
        "z": round(z, 3),
        "p_raw": p_val,
        "cohens_h": round(abs(h), 3),
    })

mmlu_p_holm = holm_bonferroni([r["p_raw"] for r in mmlu_results])
for r, ph in zip(mmlu_results, mmlu_p_holm):
    r["p_holm"] = ph

# Compute stratified stderr for TurkishMMLU overall mean = (1/9) * sqrt(sum(SE_i^2))
se_mmlu_bilge_strat = math.sqrt(sum(lm_eval_se(s[3], 100) ** 2 for s in mmlu_subjects)) / 9.0
se_mmlu_qwen_strat = math.sqrt(sum(s[5] ** 2 for s in mmlu_subjects)) / 9.0
se_mmlu_bilge_pooled = lm_eval_se(46.78, 900)
se_mmlu_qwen_pooled = lm_eval_se(64.56, 900)

benchmarks[0]["se_bilge"] = round(se_mmlu_bilge_strat, 2)
benchmarks[0]["se_qwen"] = round(se_mmlu_qwen_strat, 2)
benchmarks[0]["se_bilge_pooled"] = round(se_mmlu_bilge_pooled, 2)
benchmarks[0]["se_qwen_pooled"] = round(se_mmlu_qwen_pooled, 2)

for b in benchmarks:
    diff = b["bilge"] - b["qwen"]  # positive => Bilge leads, negative => Qwen3 leads
    se_diff = math.sqrt(b["se_bilge"] ** 2 + b["se_qwen"] ** 2)
    z = diff / se_diff
    p_val = norm_p_two_tailed(z)
    h = cohens_h(b["bilge"], b["qwen"])
    # Critical paired correlation rho required for |z_paired| >= 1.95996
    # diff^2 / (se1^2 + se2^2 - 2*rho*se1*se2) >= 1.95996^2
    z_crit = 1.959963984540054
    target_var = (diff / z_crit) ** 2
    rho_needed = (b["se_bilge"] ** 2 + b["se_qwen"] ** 2 - target_var) / (2.0 * b["se_bilge"] * b["se_qwen"])
    b["diff_bilge_minus_qwen"] = round(diff, 2)
    b["se_diff"] = round(se_diff, 2)
    b["ci95_bilge"] = [round(b["bilge"] - 1.96 * b["se_bilge"], 2), round(b["bilge"] + 1.96 * b["se_bilge"], 2)]
    b["ci95_qwen"] = [round(b["qwen"] - 1.96 * b["se_qwen"], 2), round(b["qwen"] + 1.96 * b["se_qwen"], 2)]
    b["ci95_diff"] = [round(diff - 1.96 * se_diff, 2), round(diff + 1.96 * se_diff, 2)]
    b["z"] = round(z, 3)
    b["p_raw"] = p_val
    b["cohens_h"] = round(h, 3)
    b["rho_needed_for_p05"] = round(rho_needed, 3)

bench_p_holm = holm_bonferroni([b["p_raw"] for b in benchmarks])
for b, ph in zip(benchmarks, bench_p_holm):
    b["p_holm"] = ph

# Aggregate statistics: Macro vs Micro (question-weighted) vs Category averages
total_n = sum(b["n"] for b in benchmarks)
macro_bilge = sum(b["bilge"] for b in benchmarks) / len(benchmarks)
macro_qwen = sum(b["qwen"] for b in benchmarks) / len(benchmarks)
se_macro_bilge = math.sqrt(sum(b["se_bilge"] ** 2 for b in benchmarks)) / len(benchmarks)
se_macro_qwen = math.sqrt(sum(b["se_qwen"] ** 2 for b in benchmarks)) / len(benchmarks)
se_macro_diff = math.sqrt(se_macro_bilge**2 + se_macro_qwen**2)
z_macro = (macro_bilge - macro_qwen) / se_macro_diff
p_macro = norm_p_two_tailed(z_macro)

micro_bilge = sum(b["bilge"] * b["n"] for b in benchmarks) / total_n
micro_qwen = sum(b["qwen"] * b["n"] for b in benchmarks) / total_n
se_micro_bilge = math.sqrt(sum((b["n"] / total_n) ** 2 * (b["se_bilge"] ** 2) for b in benchmarks))
se_micro_qwen = math.sqrt(sum((b["n"] / total_n) ** 2 * (b["se_qwen"] ** 2) for b in benchmarks))
se_micro_diff = math.sqrt(se_micro_bilge**2 + se_micro_qwen**2)
z_micro = (micro_bilge - micro_qwen) / se_micro_diff
p_micro = norm_p_two_tailed(z_micro)

# Category breakdown
commonsense = [b for b in benchmarks if b["category"] == "Türkçe Sağduyu & Doğal Dil"]
academic = [b for b in benchmarks if b["category"] == "Akademik & STEM"]

cs_macro_bilge = sum(b["bilge"] for b in commonsense) / len(commonsense)
cs_macro_qwen = sum(b["qwen"] for b in commonsense) / len(commonsense)
cs_se_diff = math.sqrt(sum(b["se_bilge"] ** 2 + b["se_qwen"] ** 2 for b in commonsense)) / len(commonsense)
cs_z = (cs_macro_bilge - cs_macro_qwen) / cs_se_diff

cs_n = sum(b["n"] for b in commonsense)
cs_micro_bilge = sum(b["bilge"] * b["n"] for b in commonsense) / cs_n
cs_micro_qwen = sum(b["qwen"] * b["n"] for b in commonsense) / cs_n

ac_macro_bilge = sum(b["bilge"] for b in academic) / len(academic)
ac_macro_qwen = sum(b["qwen"] for b in academic) / len(academic)
ac_se_diff = math.sqrt(sum(b["se_bilge"] ** 2 + b["se_qwen"] ** 2 for b in academic)) / len(academic)
ac_z = (ac_macro_bilge - ac_macro_qwen) / ac_se_diff

ac_n = sum(b["n"] for b in academic)
ac_micro_bilge = sum(b["bilge"] * b["n"] for b in academic) / ac_n
ac_micro_qwen = sum(b["qwen"] * b["n"] for b in academic) / ac_n

summary = {
    "total_questions": total_n,
    "macro": {
        "bilge": round(macro_bilge, 2),
        "qwen": round(macro_qwen, 2),
        "diff_bilge_minus_qwen": round(macro_bilge - macro_qwen, 2),
        "se_bilge": round(se_macro_bilge, 2),
        "se_qwen": round(se_macro_qwen, 2),
        "se_diff": round(se_macro_diff, 2),
        "ci95_diff": [
            round((macro_bilge - macro_qwen) - 1.96 * se_macro_diff, 2),
            round((macro_bilge - macro_qwen) + 1.96 * se_macro_diff, 2),
        ],
        "z": round(z_macro, 3),
        "p_raw": p_macro,
    },
    "micro": {
        "bilge": round(micro_bilge, 2),
        "qwen": round(micro_qwen, 2),
        "diff_bilge_minus_qwen": round(micro_bilge - micro_qwen, 2),
        "se_bilge": round(se_micro_bilge, 2),
        "se_qwen": round(se_micro_qwen, 2),
        "se_diff": round(se_micro_diff, 2),
        "ci95_diff": [
            round((micro_bilge - micro_qwen) - 1.96 * se_micro_diff, 2),
            round((micro_bilge - micro_qwen) + 1.96 * se_micro_diff, 2),
        ],
        "z": round(z_micro, 3),
        "p_raw": p_micro,
    },
    "categories": {
        "commonsense_4_tests": {
            "n": cs_n,
            "macro_bilge": round(cs_macro_bilge, 2),
            "macro_qwen": round(cs_macro_qwen, 2),
            "macro_diff": round(cs_macro_bilge - cs_macro_qwen, 2),
            "se_diff": round(cs_se_diff, 2),
            "z": round(cs_z, 3),
            "p_raw": norm_p_two_tailed(cs_z),
            "micro_bilge": round(cs_micro_bilge, 2),
            "micro_qwen": round(cs_micro_qwen, 2),
            "micro_diff": round(cs_micro_bilge - cs_micro_qwen, 2),
        },
        "academic_2_tests": {
            "n": ac_n,
            "macro_bilge": round(ac_macro_bilge, 2),
            "macro_qwen": round(ac_macro_qwen, 2),
            "macro_diff": round(ac_macro_bilge - ac_macro_qwen, 2),
            "se_diff": round(ac_se_diff, 2),
            "z": round(ac_z, 3),
            "p_raw": norm_p_two_tailed(ac_z),
            "micro_bilge": round(ac_micro_bilge, 2),
            "micro_qwen": round(ac_micro_qwen, 2),
            "micro_diff": round(ac_micro_bilge - ac_micro_qwen, 2),
        },
    },
    "benchmarks": benchmarks,
    "turkish_mmlu_subjects": mmlu_results,
}

out_json = OUT_DIR / "statistical_analysis.json"
out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
