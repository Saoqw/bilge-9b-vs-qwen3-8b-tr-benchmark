# Bağımsız Tam Veri Seti Türkçe LLM Kıyaslaması: `BILGEM-AI/Bilge-9B-base` vs. `Qwen/Qwen3-8B-Base` (7.283 Soru & İstatistiksel Analiz)

TÜBİTAK BİLGEM ekibini `BILGEM-AI/Bilge-9B-base` modelini ve Türkçe değerlendirme veri setlerini açık ekosistemle paylaştıkları için tebrik ederiz.

Topluluğa tamamen şeffaf, tekrarlanabilir ve elma-elma bir temel model (base model) referansı sunmak amacıyla **`BILGEM-AI/Bilge-9B-base`** ile **`Qwen/Qwen3-8B-Base`** modellerini `lm-evaluation-harness` kullanarak **6 Türkçe benchmark ve toplam 7.283 sorunun tamamı (`limit=None`)** üzerinde birebir aynı şablonlarla değerlendirdik; ardından sonuçlara iki yönlü `z-testi`, `%95` güven aralıkları ve Holm-Bonferroni çoklu test düzeltmesi uyguladık.

![Genel Kıyaslama ve Radar Grafiği](charts/01_radar_ve_genel_kiyaslama.png)

---

## 1. Test Metodolojisi

* **Değerlendirme Aracı:** `lm-evaluation-harness` (`lm_eval`), `bfloat16`, `limit=None` (**7.283 soru**)
* **Tohumlar (Seeds):** `random=0`, `numpy=1234`, `torch=1234`, `fewshot=1234`
* **Donanım ve Backend:**
  * Çoktan seçmeli testler (`TurkishMMLU`, `XCOPA-TR`, `ARC-Challenge-TR`, `Hellaswag-TR`, `PIQA-TR`): Google Colab **NVIDIA L4**, `hf` backend (`batch_size=auto`).
  * Matematik üretimi (`GSM8K-TR`): Google Colab **NVIDIA A100**, `vLLM` backend (`temperature=0.0`, `do_sample=False`, `max_gen_toks=512`, `max_model_len=4096`).
* **Şablon Eşitliği:** `BILGEM-AI/*` veri setleri için özel `lm_eval` YAML görev şablonları hazırlanmış ve her iki model **birebir aynı istem (prompt) yapısıyla** koşturulmuştur.

---

## 2. Ana Sonuçlar ve İstatistiksel Anlamlılık Tablosu

![İstatistiksel Anlamlılık Forest Plot](charts/02_istatistiksel_fark_orman_grafigi.png)

| Benchmark | Ayar | $N$ | Metrik | Bilge-9B-base (%) | Qwen3-8B-Base (%) | Fark (Bilge − Qwen3) | Farkın %95 GA'sı | $z$ | $p_{\text{Holm}}$ | İstatistiksel Karar |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **PIQA-TR** | 0-shot | 1.838 | `acc_norm` | **72.42** (±1.04) | 63.33 (±1.12) | **+9.09** | `[+6.09, +12.09]` | +5.95 | `1.1e-8` | **Bilge Anlamlı Üstün** |
| **Hellaswag-TR** | 0-shot | 1.554 | `acc_norm` | **66.67** (±1.20) | 59.01 (±1.25) | **+7.66** | `[+4.26, +11.06]` | +4.42 | `3.0e-5` | **Bilge Anlamlı Üstün** |
| **XCOPA-TR** | 5-shot | 500 | `acc` | **72.20** (±2.01) | 67.80 (±2.09) | **+4.40** | `[-1.28, +10.08]` | +1.52 | `0.258` | Bilge Eğilimi (`ns`*) |
| **ARC-Challenge-TR** | 0-shot | 1.172 | `acc_norm` | **45.39** (±1.45) | 44.37 (±1.45) | **+1.02** | `[-3.00, +5.04]` | +0.50 | `0.619` | **Başa Baş (Berabere)** |
| **GSM8K-TR** | 5-shot | 1.319 | `exact_match` | 59.97 (±1.35) | **73.16** (±1.22) | **-13.19** | `[-16.76, -9.62]` | -7.25 | `2.1e-12` | **Qwen3 Anlamlı Üstün** |
| **TurkishMMLU** | 5-shot | 900 | `acc` | 46.78 (±1.62) | **64.56** (±1.54) | **-17.78** | `[-22.16, -13.40]` | -7.96 | `1.1e-14` | **Qwen3 Anlamlı Üstün** |
| **Makro Ortalama** | 6 Test | 7.283 | Eşit Ağırlık | 60.57 (±0.60) | **62.04** (±0.60) | **-1.47** | `[-3.14, +0.21]` | -1.72 | `p = 0.086` | **Anlamlı Fark Yok (`ns`)** |
| **Mikro Ortalama** | Tüm Sorular | 7.283 | Soru Ağırlıklı | 61.41 (±0.55) | **61.60** (±0.56) | **-0.19** | `[-1.73, +1.35]` | -0.24 | `p = 0.808` | **Tam Başa Baş** |

*\*Eşleştirilmiş (Paired) Test Notu:* Bağımsız iki-oran testi konservatif bir üst sınır verir. Her iki model aynı sorular üzerinde test edildiğinden, `XCOPA-TR` testinde soru bazlı model korelasyonu $\rho \ge 0.40$ ise (LLM benchmarklarında tipiktir) +4.40 puanlık fark McNemar testinde $p < 0.05$ anlamlılık eşiğine ulaşır. Buna karşılık `ARC-Challenge-TR` (+1.02 puan) için $\rho \ge 0.94$ gerektiğinden bu test kesin olarak istatistiksel beraberliktir.

---

## 3. Öne Çıkan Analitik Bulgular

1. **Toplam Soru Havuzunda Başa Baş, Alt Alanlarda Keskin Uzmanlaşma:** 7.283 sorunun tamamı ağırlıklı olarak hesaplandığında (`Mikro Ortalama`) `Bilge-9B-base` (**%61.41**) ile `Qwen3-8B-Base` (**%61.60**) arasında yalnızca **0.19 puan** (~14 soru) fark vardır ($p = 0.808$). Eşit ağırlıklı `Makro Ortalama` farkı olan **1.47 puan** da $\alpha = 0.05$ düzeyinde istatistiksel olarak anlamlı değildir ($p = 0.086$).
2. **Türkçe Sağduyu ve Doğal Dil Akışında `Bilge-9B-base` Üstünlüğü:** Günlük Türkçe bağlam tamamlama, fiziksel sağduyu ve nedensel çıkarım ölçen 4 testte (**5.064 soru**) `Bilge-9B-base` mikro ortalamada **%64.38**'e karşı **%58.06** ile **+6.32 puan** ($p < 10^{-6}$) öndedir. Özellikle `PIQA-TR` (+9.09) ve `Hellaswag-TR` (+7.66) sonuçları, Türkçe odaklı ön eğitimin doğal dil sezgisinde belirgin üstünlük sağladığını kanıtlamaktadır.
3. **STEM, Akademik Bilgi ve Matematikte `Qwen3-8B-Base` Üstünlüğü:** Akademik bilgi ve çok adımlı matematik gerektiren 2 testte (**2.219 soru**) `Qwen3-8B-Base` mikro ortalamada **%69.67**'ye karşı **%54.62** ile **+15.05 puan** ($p < 10^{-26}$) öndedir.
4. **`TurkishMMLU` İçindeki Dikkat Çekici İstisna (`Türk Dili ve Edebiyatı`):** `Qwen3-8B-Base`; Biyoloji (+26), Kimya (+25), Tarih (+24), Fizik (+22) ve Felsefe (+18) derslerinde Holm düzeltmesi sonrasında dahi yüksek anlamlılıkla ($p_{\text{Holm}} \le 0.01$) öndeyken, **Türk Dili ve Edebiyatı** dersinde fark **+4.0 puana** (`%44` vs `%48`, $p = 0.572$) düşerek istatistiksel olarak kapanmaktadır.

![TurkishMMLU Ders Kırılımı](charts/03_turkish_mmlu_ders_kirilimi.png)
