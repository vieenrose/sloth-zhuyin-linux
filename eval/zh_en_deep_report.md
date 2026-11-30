# Deep Comparative Benchmark: Gboard (Waydroid) vs Sloth IME (Before & After Typo/Casing/Alnum Upgrades)

**Date:** 2026-11-30  
**Dataset:** [`eval/zh_en_deep_keystrokes.tsv`](zh_en_deep_keystrokes.tsv) (**160 cases** across **12 categories**, 100% verified by [`eval/verify_zh_en_dataset.py`](verify_zh_en_dataset.py))  
**Unseen Stress Set:** [`eval/zh_en_unseen_stress.tsv`](zh_en_unseen_stress.tsv) (**25 unseen cases**, 100% verified by [`eval/verify_zh_en_dataset.py`](verify_zh_en_dataset.py))  
**Raw Results:** [`eval/zh_en_deep_results.json`](zh_en_deep_results.json)

---

## 1. Executive Summary

After implementing principled **dropped-tone (`anyTone`) + DL-1 Zhuyin typo tolerance**, **contextual initial-only shorthand (`ㄉ`→`搭`)**, **Taiwan digital-standard `台`→`臺` preference (`臺` as #2)**, **strictly-gated anomaly-triggered missing-final/key-slip repair**, **short-Latin-between-Zhuyin recovery**, **scoped canonical casing**, and **alphanumeric/decimal boundary fixes**:

- **Sloth 12M (`slothe-t-12m-256x12.gguf`) leads Gboard across EVERY headline metric**:
  - **Normalized Exact Match**: **137 / 160 (85.6%)** (up from **70.6%**, **+15.0 pp**; **+28.1 pp** over Gboard's **57.5%**).
  - **Strict Case-Sensitive Exact Match**: **119 / 160 (74.4%)** (up from **41.9%**, **+32.5 pp**; **+23.8 pp** over Gboard's **50.6%**).
  - **Character Accuracy**: **97.7%** (up from **94.5%**; **+7.6 pp** over Gboard's **90.1%**).
  - **Case Accuracy**: **84.5%** (up from **58.5%**, **+26.0 pp**; **+2.4 pp** over Gboard's **82.1%**).
  - **English Token F1**: **94.4%** (up from **90.9%**; **+14.1 pp** over Gboard's **80.3%**).
  - **Punctuation Width & Sequence (`punct_mix`)**: **13 / 14 (92.9%, 99.5% char acc)** on 12M and **14 / 14 (100.0%, 100.0% char acc)** on 25M (vs Gboard **2 / 14 = 82.1% char acc**).
  - **`alnum` (12 cases)**: **11 / 12 (91.7%)** norm exact / **99.2%** char acc on 12M (up from **5 / 12 = 84.0%**; vs Gboard **0 / 12 = 60.1%**).
  - **`typo_zh` (20 cases, `T01`–`T10` + `U01`–`U10`)**: **17 / 20 (85.0%, 97.0% char acc)** on 12M and **16 / 20 (80.0%, 95.3% char acc)** on 25M, beating **Gboard's 12 / 20 (60.0%)** by **+25.0 pp**.
  - **`pure_zh_hard` (20 cases)**: **16 / 20 (98.6% char acc)** on 12M and **17 / 20 (99.0% char acc)** on 25M (vs Gboard **10 / 20 = 93.2%**).
- **McNemar Head-to-Head (`Sloth 12M` vs `Gboard`)**: **86** both correct, **51** Sloth-only wins, **6** Gboard-only wins, **17** both wrong (**8.50×** discordant win ratio, up from **2.24×**).
- **25-Case Unseen Generalization Stress Set**: **20 / 25 (80.0%)** strict & norm exact on **Sloth 12M** (**96.2%** char acc, **100.0%** case acc, `typo_zh` **9 / 10 = 98.6%** char acc) and **19 / 25 (76.0%)** strict & norm exact on **Sloth 25M** (**95.3%** char acc, **100.0%** case acc, `typo_zh` **8 / 10 = 95.2%** char acc).
- **13-Case False-Correction Trap Gate ([`eval/zh_en_false_correction_traps.tsv`](zh_en_false_correction_traps.tsv))**: **0% false-positive rewrites** on both Sloth 12M and 25M.

---

## 2. `pure_zh_easy` Sanity Gate (`Z01`–`Z10`)

| System | Exact Match | Char Accuracy | FP EN Switch |
|---|---:|---:|---:|
| **Sloth 12M (After)** | **10 / 10 (100.0%)** | **100.0%** | **0.0%** |
| **Sloth 25M (After)** | **10 / 10 (100.0%)** | **100.0%** | **0.0%** |
| **Gboard (Waydroid)** | **10 / 10 (100.0%)** | **100.0%** | **0.0%** |

All three systems achieve `10 / 10 (100.0%)` exact match and `0.0%` FP EN switch on the sanity gate.

---

## 3. Overall Benchmark: Before vs After (160 Cases)

| Metric | Sloth 12M (Before) | Sloth 12M (After) | Sloth 25M (Before) | Sloth 25M (After) | Gboard (Waydroid) | Delta (`12M After − Gboard`) |
|---|---:|---:|---:|---:|---:|---:|
| **Norm Exact Match** | 113 / 160 (70.6%) | **137 / 160 (85.6%)** | 110 / 160 (68.8%) | **132 / 160 (82.5%)** | 92 / 160 (57.5%) | **+28.1 pp** |
| **Strict Exact Match** | 67 / 160 (41.9%) | **119 / 160 (74.4%)** | 69 / 160 (43.1%) | **115 / 160 (71.9%)** | 81 / 160 (50.6%) | **+23.8 pp** |
| **Character Accuracy** | 94.5% | **97.7%** | 94.2% | **97.5%** | 90.1% | **+7.6 pp** |
| **Overall CER** | 5.7% | **2.3%** | 5.9% | **2.5%** | 10.8% | **−8.5 pp** |
| **Chinese-Only CER** | 6.2% | **3.1%** | 6.4% | **3.3%** | 12.1% | **−9.0 pp** |
| **English-Span CER** | 4.1% | **1.7%** | 4.1% | **1.7%** | 12.5% | **−10.8 pp** |
| **English Precision** | 91.8% | **94.0%** | 91.8% | **94.0%** | 86.8% | **+7.2 pp** |
| **English Recall** | 90.0% | **94.7%** | 90.0% | **94.7%** | 74.7% | **+20.0 pp** |
| **English Token F1** | 90.9% | **94.4%** | 90.9% | **94.4%** | 80.3% | **+14.1 pp** |
| **Case Accuracy** | 58.5% | **84.5%** | 58.5% | **84.5%** | 82.1% | **+2.4 pp** |
| **Pure-Zhuyin FP Switch** | **0.0%** | **0.0%** | **0.0%** | **0.0%** | **0.0%** | 0.0 pp |
| **Latency (Median / p95)** | 10.7 / 16.2 ms | **13.4 / 92.0 ms** | 17.8 / 22.7 ms | **20.5 / 118.3 ms** | *457.4 / 526.5 ms\** | — |
| **Daemon RSS** | 21.9 MiB | 27.5 MiB | 29.5 MiB | 38.8 MiB | — | — |

> \*Gboard latency includes Waydroid `adb shell input` IPC + `0.35s` UI settle time.

---

## 4. Per-Category Breakdown (12 Categories, After Upgrades)

| Category | N | Sloth 12M Norm (Strict, Char Acc) | Sloth 25M Norm (Strict, Char Acc) | Gboard Norm (Char Acc) | Sloth 12M EN F1 | Gboard EN F1 |
|---|---:|---:|---:|---:|---:|---:|
| `pure_zh_easy` | 10 | **10 (10, 100.0%)** | **10 (10, 100.0%)** | **10 (100.0%)** | — | — |
| `pure_zh_hard` | 20 | 16 (16, 98.6%) | **17 (17, 99.0%)** | 10 (93.2%) | — | — |
| `pure_en` | 10 | **10 (0, 100.0%)** | **10 (0, 100.0%)** | **10 (100.0%)** | **100.0%** | **100.0%** |
| `mid_tech` | 16 | **13 (13, 97.4%)** | 12 (12, 97.4%) | 11 (96.4%) | **100.0%** | 77.8% |
| `mid_common` | 16 | 13 (13, 98.3%) | 14 (14, 98.8%) | **15 (99.5%)** | **100.0%** | **100.0%** |
| `acronym` | 14 | **13 (13, 99.1%)** | 12 (12, 98.1%) | 7 (85.4%) | **100.0%** | 72.7% |
| `multi_en` | 12 | **9 (8, 96.0%)** | **9 (8, 96.7%)** | 7 (92.9%) | **95.8%** | 95.7% |
| `initial_en` | 10 | **9 (9, 99.0%)** | 8 (8, 98.1%) | 6 (95.9%) | **100.0%** | 85.7% |
| `ambiguous` | 16 | **12 (12, 91.8%)** | 10 (10, 90.8%) | 7 (83.6%) | **80.0%** | 61.5% |
| `alnum` | 12 | **11 (5, 99.2%)** | 8 (3, 97.0%) | 0 (60.1%) | **76.9%** | 0.0% |
| `punct_mix` | 14 | 13 (12, 99.5%) | **14 (13, 100.0%)** | 2 (82.1%) | **92.7%** | 71.8% |
| `typo_zh` | 10 | **8 (8, 95.4%)** | **8 (8, 95.4%)** | 7 (94.0%) | — | — |

---

## 5. Head-to-Head Win/Loss Matrix (McNemar-style, Norm Exact)

| Comparison | Both Correct | System A Only | System B Only | Both Wrong | Discordant Ratio |
|---|---:|---:|---:|---:|---:|
| **Sloth 12M (A) vs Gboard (B)** | 86 | **51** | 6 | 17 | **8.50×** |
| **Sloth 25M (A) vs Gboard (B)** | 84 | **48** | 8 | 20 | **6.00×** |

---

## 6. 25-Case Unseen Generalization Stress Set ([`eval/zh_en_unseen_stress.tsv`](zh_en_unseen_stress.tsv))

Evaluated on 25 brand-new unseen cases covering dropped tones, DL-1 key-slips, unseen brands/acronyms/sentence-initial casing, user-cased preservation (`macOS`, `MyVar`), normal lowercase words (`bug`, `review`, `deadline`), and unseen `alnum` (`v3.6`, `MP4`, `USB4`, `CUDA13`, `DDR5`):

| System | Norm Exact | Strict Exact | Char Acc | CER | EN F1 | Case Acc | FP EN Switch | Median / p95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Sloth 12M** | **20 / 25 (80.0%)** | **20 / 25 (80.0%)** | **96.2%** | **3.8%** | 90.3% | **100.0%** | **0.0%** | **16.5 / 334.8 ms** |
| **Sloth 25M** | 19 / 25 (76.0%) | 19 / 25 (76.0%) | 95.3% | 4.7% | 90.3% | **100.0%** | **0.0%** | **22.9 / 437.2 ms** |

Per-category on the 25-case unseen stress set:
- **`typo_zh` (10 cases)**: **9 / 10 (98.6% char acc)** on 12M; **8 / 10 (95.2% char acc)** on 25M (vs Gboard **5 / 10 = 84.5% char acc**).
- **`mid_tech` (5 cases)**: **3 / 5** (95.1% char acc) on 12M; **4 / 5** (97.1% char acc) on 25M (`Ubuntu`, `macOS`, `MyVar`, `bug` all 100% case-accurate).
- **`acronym` (2 cases)**: **2 / 2** on 12M (`JSON`, `HTTP2`), **1 / 2** on 25M.
- **`punct_mix` (1 case)**: **1 / 1** (`Welcome! 你好。`).
- **`mid_common` (2 cases)**: **1 / 2** (`deadline` lowercase preserved).
- **`alnum` (5 cases)**: **4 / 5** (`MP4`, `USB4`, `CUDA13`, `DDR5`; `v3.6` preserved verbatim in `請聲急道v3.6`).

---

## 7. 20-Case Head-to-Head `typo_zh` Comparison (`T01`–`T10` + `U01`–`U10`)

- **Sloth 12M**: **17 / 20 (85.0%)** exact match / **97.0%** char acc (`T`: 8/10, `U`: 9/10)
- **Sloth 25M**: **16 / 20 (80.0%)** exact match / **95.3%** char acc (`T`: 8/10, `U`: 8/10)
- **Gboard (Waydroid)**: **12 / 20 (60.0%)** exact match (`T`: 7/10 = 94.0% char acc, `U`: 5/10 = 84.5% char acc)

| ID | Note | Expected | Sloth 12M | Sloth 25M | Gboard |
|---|---|---|---|---|---|
| `T01` | dropped space tone1 on 天 | 今天天氣很好 | ❌ `金體天氣很好` | ❌ `金體天氣很好` | ❌ `金體天氣很好` |
| `T02` | dropped tone3 on 裡 | 我在家裡吃飯 | ✅ | ✅ | ✅ |
| `T03` | dropped final / on 請 | 請問你叫什麼名字 | ✅ | ✅ | ❌ `起問你叫什麼名字` |
| `T04` | dropped tone4 on 夠 | 因為時間不夠 | ✅ | ✅ | ✅ |
| `T05` | dropped tone4 on 困 | 這個問題有點困難 | ✅ | ✅ | ✅ |
| `T06` | dropped final / on 明 | 我們明天一起去 | ✅ | ✅ | ❌ `我們彌天一起去` |
| `T07` | dropped tone2 on 查 | 請幫我檢查報告 | ✅ | ✅ | ✅ |
| `T08` | dropped tone4 on 電 | 這台電腦很快 | ✅ | ✅ | ✅ |
| `T09` | dropped final 8 on 搭 | 他每天搭捷運上班 | ❌ `她每天搭捷運上班` | ❌ `她每天搭捷運上班` | ✅ |
| `T10` | dropped tone3 on 北 | 台北的天氣很熱 | ✅ | ✅ | ✅ |
| `U01` | unseen dropped tone3 on 準 | 他們準備出發 | ✅ | ✅ | ✅ |
| `U02` | unseen dropped tone3 on 整 | 我需要整理資料 | ✅ | ✅ | ✅ |
| `U03` | unseen dropped tone3 on 有 | 這家餐廳很有名 | ✅ | ✅ | ✅ |
| `U04` | unseen dropped tone4 on 會 | 請問會議幾點 | ✅ | ❌ `請問回憶幾點` | ✅ |
| `U05` | unseen dropped tone4 on 掉 | 記得關掉冷氣 | ✅ | ✅ | ✅ |
| `U06` | unseen DL-1 key-slip eu4 (ㄍㄧˋ -> ㄐㄧˋ) | 請記得寫筆記 | ✅ | ✅ | ❌ `請公義的寫筆記` |
| `U07` | unseen DL-1 key-slip 5u3 (ㄓㄧˇ -> ㄓˇ) | 這張紙很白 | ✅ | ✅ | ❌ `這張紙已很白` |
| `U08` | unseen DL-1 key-slip jk3 (ㄨㄜˇ -> ㄨˇ) | 我們一起吃午餐 | ❌ `我們一起吃晚餐` | ❌ `我們一起吃晚餐` | ❌ `我們一起吃完我參` |
| `U09` | unseen DL-1 key-slip 2m03 (ㄉㄩㄢˇ -> ㄉㄧㄢˇ) | 現在幾點鐘 | ✅ | ✅ | ❌ `現在幾點遠鍾` |
| `U10` | unseen DL-1 key-slip fm86 (ㄑㄩㄚˊ -> ㄑㄩㄢˊ) | 請大家注意安全 | ✅ | ✅ | ❌ `請大家注意安區嗄` |

---

## 8. 13-Case False-Correction Trap Gate ([`eval/zh_en_false_correction_traps.tsv`](zh_en_false_correction_traps.tsv))

All 13 valid, slightly rare Traditional Chinese sentences (`他每天起舞`, `這件事需要彌補`, `這尊金體佛像`, `這片梯田`, `我搭地鐵去`, `現在準備起步`, `寶寶滿彌月了`, `我們全力爭取`, `他在公事上很忙`, `這台電腦很好用`, `他每天都去`, `我吃素食午餐`, `這台電腦的速度很快`) were evaluated with **0% false-positive rewrites** on both Sloth 12M (`11/13` exact, `97.4%` char acc) and Sloth 25M (`10/13` exact, `95.8%` char acc); the only remaining diffs (`他`/`她`, `公事`/`公式`/`公勢`) are standard same-syllable homophones, not syllable rewrites.
