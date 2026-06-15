# Multilingual Translation Benchmark — Cross-System Comparison

Three systems on 18 English sentences → 11 target languages, then back to English.
Gold refs (forward): es / hi / ta. Silver (Google MT) for the rest.
Round-trip uses the *original* English source as reference.

## 1. Forward direction (en → XX) — aggregate

| Metric | Helsinki-NLP | NLLB-200 | ArgosTranslate | Winner | Margin |
|---|---:|---:|---:|---|---:|
| Successful langs | 11 | 11 | 7 | **Helsinki-NLP** | 0 |
| Avg throughput (sent/s) ↑ | 0.77 | 0.15 | 1.97 | **ArgosTranslate** | 1.20 |
| Avg P50 latency (s) ↓ | 1.345 | 6.015 | 0.619 | **ArgosTranslate** | 0.727 |
| Avg RAM (MB) ↓ | 14 | 2980 | 134 | **Helsinki-NLP** | 121 |
| Avg model size (MB) ↓ | 168 | 2354 | 103 | **ArgosTranslate** | 65 |
| Avg load time (s) ↓ | 6.4 | 6.2 | 2.5 | **ArgosTranslate** | 3.7 |

## 2. Forward per-language BLEU ↑

| Lang | Helsinki-NLP | NLLB-200 | ArgosTranslate | Best |
|---|---:|---:|---:|---|
| hi | 0.38 | 0.40 | 0.42 | **ArgosTranslate** |
| fr | 56.89 | 56.70 | 57.65 | **ArgosTranslate** |
| de | 40.02 | 43.08 | 37.12 | **NLLB-200** |
| es | 1.51 | 1.93 | 1.86 | **NLLB-200** |
| bn | 17.95 | 46.12 | 17.21 | **NLLB-200** |
| ja | 0.00 | 0.00 | 0.00 | **Helsinki-NLP** |
| ko | 1.35 | 46.76 | 35.96 | **NLLB-200** |
| ta | 0.79 | 1.07 | — | **NLLB-200** |
| te | 17.11 | 39.21 | — | **NLLB-200** |
| kn | 15.46 | 54.17 | — | **NLLB-200** |
| ml | 7.78 | 37.25 | — | **NLLB-200** |

## 2. Forward per-language chrF++ ↑

| Lang | Helsinki-NLP | NLLB-200 | ArgosTranslate | Best |
|---|---:|---:|---:|---|
| hi | 10.22 | 10.42 | 11.01 | **ArgosTranslate** |
| fr | 72.97 | 72.37 | 73.26 | **ArgosTranslate** |
| de | 62.63 | 63.38 | 59.44 | **NLLB-200** |
| es | 21.08 | 20.71 | 20.73 | **Helsinki-NLP** |
| bn | 44.33 | 68.41 | 44.35 | **NLLB-200** |
| ja | 6.60 | 21.47 | 29.99 | **ArgosTranslate** |
| ko | 3.16 | 39.85 | 31.00 | **NLLB-200** |
| ta | 19.09 | 22.18 | — | **NLLB-200** |
| te | 45.82 | 69.30 | — | **NLLB-200** |
| kn | 47.86 | 76.73 | — | **NLLB-200** |
| ml | 40.55 | 66.58 | — | **NLLB-200** |

## 2. Forward per-language TER ↓

| Lang | Helsinki-NLP | NLLB-200 | ArgosTranslate | Best |
|---|---:|---:|---:|---|
| hi | 124.79 | 124.63 | 125.78 | **NLLB-200** |
| fr | 31.87 | 33.33 | 30.13 | **ArgosTranslate** |
| de | 47.53 | 44.92 | 48.96 | **NLLB-200** |
| es | 98.70 | 97.67 | 96.63 | **ArgosTranslate** |
| bn | 66.57 | 35.66 | 64.34 | **NLLB-200** |
| ja | 4829.63 | 1411.11 | 229.63 | **ArgosTranslate** |
| ko | 110.33 | 82.20 | 89.89 | **NLLB-200** |
| ta | 102.49 | 108.24 | — | **Helsinki-NLP** |
| te | 77.63 | 44.36 | — | **NLLB-200** |
| kn | 70.72 | 33.07 | — | **NLLB-200** |
| ml | 82.20 | 50.85 | — | **NLLB-200** |

## 3. Forward per-language throughput (sent/s, higher = better)

| Lang | Helsinki-NLP | NLLB-200 | ArgosTranslate | Fastest |
|---|---:|---:|---:|---|
| hi | 1.58 | 0.17 | 3.71 | **ArgosTranslate** |
| fr | 1.47 | 0.16 | 3.62 | **ArgosTranslate** |
| de | 0.71 | 0.16 | 1.14 | **ArgosTranslate** |
| es | 0.69 | 0.17 | 1.35 | **ArgosTranslate** |
| bn | 0.67 | 0.14 | 1.36 | **ArgosTranslate** |
| ja | 0.47 | 0.12 | 1.40 | **ArgosTranslate** |
| ko | 0.48 | 0.18 | 1.17 | **ArgosTranslate** |
| ta | 0.77 | 0.13 | — | **Helsinki-NLP** |
| te | 0.57 | 0.14 | — | **Helsinki-NLP** |
| kn | 0.44 | 0.14 | — | **Helsinki-NLP** |
| ml | 0.63 | 0.14 | — | **Helsinki-NLP** |

## 5. Verdict

- **Best translation quality (forward avg chrF++):** NLLB-200  (+9.77 over runner-up)
- **Fastest (forward avg sent/s):** ArgosTranslate  (1.20 ahead)
- **Best language coverage:** Helsinki-NLP
