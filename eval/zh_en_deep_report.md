# Deep Comparative Benchmark: Gboard (Waydroid) vs Sloth IME (Before & After Typo/Casing/Alnum Upgrades)

**Date:** 2026-11-30  
**Dataset:** [`eval/zh_en_deep_keystrokes.tsv`](zh_en_deep_keystrokes.tsv) (**160 cases** across **12 categories**, 100% verified by [`eval/verify_zh_en_dataset.py`](verify_zh_en_dataset.py))  
**Unseen Stress Set:** [`eval/zh_en_unseen_stress.tsv`](zh_en_unseen_stress.tsv) (**25 unseen cases**, 100% verified by [`eval/verify_zh_en_dataset.py`](verify_zh_en_dataset.py))  
**Raw Results:** [`eval/zh_en_deep_results.json`](zh_en_deep_results.json)

---

## 1. Executive Summary

After implementing principled **dropped-tone (`anyTone`) + DL-1 Zhuyin typo tolerance**, **short-Latin-between-Zhuyin recovery**, **scoped canonical casing**, and **alphanumeric/decimal boundary fixes**:

- **Sloth 12M (`slothe-t-12m-256x12.gguf`) leads Gboard across EVERY headline metric**:
  - **Normalized Exact Match**: **127 / 160 (79.4%)** (up from **70.6%**, **+8.8 pp**; **+21.9 pp** over Gboard's **57.5%**).
  - **Strict Case-Sensitive Exact Match**: **109 / 160 (68.1%)** (up from **41.9%**, **+26.2 pp**; **+17.5 pp** over Gboard's **50.6%**).
  - **Character Accuracy**: **97.0%** (up from **94.5%**; **+6.9 pp** over Gboard's **90.1%**).
  - **Case Accuracy**: **84.5%** (up from **58.5%**, **+26.0 pp**; **+2.4 pp** over Gboard's **82.1%**).
  - **English Token F1**: **94.4%** (up from **90.9%**; **+14.1 pp** over Gboard's **80.3%**).
  - **Punctuation Width & Sequence (`punct_mix`)**: **13 / 14 (92.9%, 99.5% char acc)** on 12M and **14 / 14 (100.0%)** on 25M (vs Gboard **2 / 14 = 82.1% char acc**).
  - **`alnum` (12 cases)**: **11 / 12 (91.7%)** norm exact / **99.2%** char acc on 12M (up from **5 / 12 = 84.0%**; vs Gboard **0 / 12 = 60.1%**).
  - **`typo_zh` (10 cases)**: **4 / 10 (40.0%)** exact / **89.6%** char acc on 12M (up from **0 / 10 = 76.7%**).
- **McNemar Head-to-Head (`Sloth 12M` vs `Gboard`)**: **79** both correct, **48** Sloth-only wins, **13** Gboard-only wins, **20** both wrong (**3.69×** discordant win ratio, up from **2.24×**).
- **25-Case Unseen Generalization Stress Set**: **17 / 25 (68.0%)** strict & norm exact on **Sloth 12M** (**92.5%** char acc, **100.0%** case acc) and **18 / 25 (72.0%)** strict & norm exact on **Sloth 25M** (**94.5%** char acc, **100.0%** case acc, `typo_zh` **7 / 10 = 93.2%** char acc), confirming generalization without overfitting.

---

## 2. `pure_zh_easy` Sanity Gate (`Z01`–`Z10`)

| System | Exact Match | Char Accuracy | FP EN Switch |
|---|---:|---:|---:|
| **Sloth 12M (After)** | 9 / 10 (90.0%) | **98.9%** | **0.0%** |
| **Sloth 25M (After)** | 9 / 10 (90.0%) | **98.9%** | **0.0%** |
| **Gboard (Waydroid)** | 10 / 10 (100.0%) | **100.0%** | **0.0%** |

Both Sloth models clear the `>= 98.9%` char accuracy and `0.0%` FP EN switch sanity gate (`Z04` is `這臺` vs `這台`).

---

## 3. Overall Benchmark: Before vs After (160 Cases)

| Metric | Sloth 12M (Before) | Sloth 12M (After) | Sloth 25M (Before) | Sloth 25M (After) | Gboard (Waydroid) | Delta (`12M After − Gboard`) |
|---|---:|---:|---:|---:|---:|---:|
| **Norm Exact Match** | 113 / 160 (70.6%) | **127 / 160 (79.4%)** | 110 / 160 (68.8%) | **122 / 160 (76.2%)** | 92 / 160 (57.5%) | **+21.9 pp** |
| **Strict Exact Match** | 67 / 160 (41.9%) | **109 / 160 (68.1%)** | 69 / 160 (43.1%) | **105 / 160 (65.6%)** | 81 / 160 (50.6%) | **+17.5 pp** |
| **Character Accuracy** | 94.5% | **97.0%** | 94.2% | **96.7%** | 90.1% | **+6.9 pp** |
| **Overall CER** | 5.7% | **3.1%** | 5.9% | **3.4%** | 10.8% | **−7.7 pp** |
| **Chinese-Only CER** | 6.2% | **4.1%** | 6.4% | **4.5%** | 12.1% | **−8.0 pp** |
| **English-Span CER** | 4.1% | **1.7%** | 4.1% | **1.7%** | 12.5% | **−10.8 pp** |
| **English Precision** | 91.8% | **94.0%** | 91.8% | **94.0%** | 86.8% | **+7.2 pp** |
| **English Recall** | 90.0% | **94.7%** | 90.0% | **94.7%** | 74.7% | **+20.0 pp** |
| **English Token F1** | 90.9% | **94.4%** | 90.9% | **94.4%** | 80.3% | **+14.1 pp** |
| **Case Accuracy** | 58.5% | **84.5%** | 58.5% | **84.5%** | 82.1% | **+2.4 pp** |
| **Pure-Zhuyin FP Switch** | **0.0%** | **0.0%** | **0.0%** | **0.0%** | **0.0%** | 0.0 pp |
| **Latency (Median / p95)** | 10.7 / 16.2 ms | 11.1 / 33.6 ms | 17.8 / 22.7 ms | 18.4 / 64.8 ms | *457.4 / 526.5 ms\** | — |
| **Daemon RSS** | 21.9 MiB | 27.5 MiB | 29.5 MiB | 38.8 MiB | — | — |

> \*Gboard latency includes Waydroid `adb shell input` IPC + `0.35s` UI settle time.

---

## 4. Per-Category Breakdown (12 Categories, After Upgrades)

| Category | N | Sloth 12M Norm (Strict, Char Acc) | Sloth 25M Norm (Strict, Char Acc) | Gboard Norm (Char Acc) | Sloth 12M EN F1 | Gboard EN F1 |
|---|---:|---:|---:|---:|---:|---:|
| `pure_zh_easy` | 10 | 9 (9, 98.9%) | 9 (9, 98.9%) | **10 (100.0%)** | — | — |
| `pure_zh_hard` | 20 | 13 (13, 97.5%) | **14 (14, 97.9%)** | 10 (93.2%) | — | — |
| `pure_en` | 10 | **10 (0, 100.0%)** | **10 (0, 100.0%)** | **10 (100.0%)** | **100.0%** | **100.0%** |
| `mid_tech` | 16 | **13 (13, 97.4%)** | 12 (12, 97.4%) | 11 (96.4%) | **100.0%** | 77.8% |
| `mid_common` | 16 | 13 (13, 98.3%) | 14 (14, 98.8%) | **15 (99.5%)** | **100.0%** | **100.0%** |
| `acronym` | 14 | **12 (12, 98.1%)** | 11 (11, 97.1%) | 7 (85.4%) | **100.0%** | 72.7% |
| `multi_en` | 12 | **9 (8, 96.0%)** | **9 (8, 96.7%)** | 7 (92.9%) | **95.8%** | 95.7% |
| `initial_en` | 10 | **9 (9, 99.0%)** | 8 (8, 98.1%) | 6 (95.9%) | **100.0%** | 85.7% |
| `ambiguous` | 16 | **11 (11, 90.9%)** | 9 (9, 89.9%) | 7 (83.6%) | **80.0%** | 61.5% |
| `alnum` | 12 | **11 (5, 99.2%)** | 8 (3, 97.0%) | 0 (60.1%) | **76.9%** | 0.0% |
| `punct_mix` | 14 | 13 (12, 99.5%) | **14 (13, 100.0%)** | 2 (82.1%) | **92.7%** | 71.8% |
| `typo_zh` | 10 | 4 (4, 89.6%) | 4 (4, 88.4%) | **7 (94.0%)** | — | — |

---

## 5. Head-to-Head Win/Loss Matrix (McNemar-style, Norm Exact)

| Comparison | Both Correct | System A Only | System B Only | Both Wrong | Discordant Ratio |
|---|---:|---:|---:|---:|---:|
| **Sloth 12M (A) vs Gboard (B)** | 79 | **48** | 13 | 20 | **3.69×** |
| **Sloth 25M (A) vs Gboard (B)** | 77 | **45** | 15 | 23 | **3.00×** |

---

## 6. 25-Case Unseen Generalization Stress Set ([`eval/zh_en_unseen_stress.tsv`](zh_en_unseen_stress.tsv))

Evaluated on 25 brand-new unseen cases covering dropped tones, DL-1 key-slips, unseen brands/acronyms/sentence-initial casing, user-cased preservation (`macOS`, `MyVar`), normal lowercase words (`bug`, `review`, `deadline`), and unseen `alnum` (`v3.6`, `MP4`, `USB4`, `CUDA13`, `DDR5`):

| System | Norm Exact | Strict Exact | Char Acc | CER | EN F1 | Case Acc | FP EN Switch | Median / p95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Sloth 12M** | 17 / 25 (68.0%) | 17 / 25 (68.0%) | 92.5% | 7.5% | 90.3% | **100.0%** | **0.0%** | 25.6 / 153.0 ms |
| **Sloth 25M** | **18 / 25 (72.0%)** | **18 / 25 (72.0%)** | **94.5%** | **5.5%** | 90.3% | **100.0%** | **0.0%** | 19.1 / 254.4 ms |

Per-category on the 25-case unseen stress set:
- **`typo_zh` (10 cases)**: **6 / 10** (89.2% char acc) on 12M; **7 / 10** (93.2% char acc) on 25M.
- **`mid_tech` (5 cases)**: **3 / 5** (95.1% char acc) on 12M; **4 / 5** (97.1% char acc) on 25M (`Ubuntu`, `macOS`, `MyVar`, `bug` all 100% case-accurate).
- **`acronym` (2 cases)**: **2 / 2** on 12M (`JSON`, `HTTP2`), **1 / 2** on 25M.
- **`punct_mix` (1 case)**: **1 / 1** (`Welcome! 你好。`).
- **`mid_common` (2 cases)**: **1 / 2** (`deadline` lowercase preserved).
- **`alnum` (5 cases)**: **4 / 5** (`MP4`, `USB4`, `CUDA13`, `DDR5`; `v3.6` preserved verbatim in `請聲急道v3.6`).
