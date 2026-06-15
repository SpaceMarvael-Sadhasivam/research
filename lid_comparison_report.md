# Language ID Model Comparison

**Audio:** 36 labeled clips under `audio/labeled/`.
**Metric:** top-1 language label, softmax confidence, per-file inference seconds.

## Per-language accuracy on labeled clips

| Language | speechbrain/lang-id-voxlingua107-ecapa | facebook/mms-lid-256 | facebook/mms-lid-1024 |
|---|---|---|---|
| en (English) | 3/3 | 3/3 | 3/3 |
| hi (Hindi) | 3/3 | 3/3 | 3/3 |
| ta (Tamil) | 3/3 | 3/3 | 3/3 |
| te (Telugu) | 3/3 | 3/3 | 3/3 |
| kn (Kannada) | 3/3 | 3/3 | 3/3 |
| ml (Malayalam) | 3/3 | 3/3 | 3/3 |
| bn (Bengali) | 3/3 | 3/3 | 3/3 |
| fr (French) | 3/3 | 3/3 | 3/3 |
| de (German) | 3/3 | 3/3 | 3/3 |
| es (Spanish) | 2/3 | 3/3 | 3/3 |
| ko (Korean) | 3/3 | 3/3 | 3/3 |
| ja (Japanese) | 3/3 | 3/3 | 3/3 |
| **Overall** | **35/36 (97.2%)** | **36/36 (100.0%)** | **36/36 (100.0%)** |

## Per-file predictions

Format: `top1_label  (p=confidence, t=seconds)`. Bold = correct vs. ground truth.

| File | GT | speechbrain/lang-id-voxlingua107-ecapa | facebook/mms-lid-256 | facebook/mms-lid-1024 |
|---|---|---|---|---|
| labeled/bn_1.mp3 | bn | **bn: Bengali (p=1.000, t=0.57s)** | **ben (p=1.000, t=29.58s)** | **ben (p=0.999, t=24.08s)** |
| labeled/bn_2.mp3 | bn | **bn: Bengali (p=1.000, t=0.44s)** | **ben (p=1.000, t=15.26s)** | **ben (p=0.999, t=16.64s)** |
| labeled/bn_3.mp3 | bn | **bn: Bengali (p=1.000, t=0.44s)** | **ben (p=1.000, t=15.50s)** | **ben (p=0.999, t=13.32s)** |
| labeled/de_1.mp3 | de | **de: German (p=1.000, t=0.44s)** | **deu (p=1.000, t=15.40s)** | **deu (p=0.999, t=13.62s)** |
| labeled/de_2.mp3 | de | **de: German (p=1.000, t=0.39s)** | **deu (p=1.000, t=14.73s)** | **deu (p=0.999, t=14.21s)** |
| labeled/de_3.mp3 | de | **de: German (p=1.000, t=0.45s)** | **deu (p=1.000, t=14.97s)** | **deu (p=0.999, t=14.82s)** |
| labeled/en_1.mp3 | en | **en: English (p=0.999, t=0.38s)** | **eng (p=0.998, t=14.46s)** | **eng (p=0.999, t=12.61s)** |
| labeled/en_2.mp3 | en | **en: English (p=1.000, t=0.38s)** | **eng (p=0.996, t=13.67s)** | **eng (p=0.999, t=11.72s)** |
| labeled/en_3.mp3 | en | **en: English (p=1.000, t=0.38s)** | **eng (p=0.997, t=14.65s)** | **eng (p=0.999, t=9.07s)** |
| labeled/es_1.mp3 | es | **es: Spanish (p=0.800, t=0.46s)** | **spa (p=0.997, t=14.71s)** | **spa (p=0.996, t=7.36s)** |
| labeled/es_2.mp3 | es | gl: Galician (p=0.513, t=0.39s) | **spa (p=0.982, t=13.88s)** | **spa (p=0.986, t=5.94s)** |
| labeled/es_3.mp3 | es | **es: Spanish (p=0.978, t=0.42s)** | **spa (p=0.997, t=13.23s)** | **spa (p=0.994, t=6.19s)** |
| labeled/fr_1.mp3 | fr | **fr: French (p=1.000, t=0.46s)** | **fra (p=1.000, t=14.28s)** | **fra (p=1.000, t=6.47s)** |
| labeled/fr_2.mp3 | fr | **fr: French (p=1.000, t=0.41s)** | **fra (p=1.000, t=9.45s)** | **fra (p=1.000, t=6.09s)** |
| labeled/fr_3.mp3 | fr | **fr: French (p=1.000, t=0.38s)** | **fra (p=1.000, t=7.27s)** | **fra (p=1.000, t=5.70s)** |
| labeled/hi_1.mp3 | hi | **hi: Hindi (p=0.998, t=0.51s)** | **hin (p=0.999, t=8.93s)** | **hin (p=0.994, t=8.28s)** |
| labeled/hi_2.mp3 | hi | **hi: Hindi (p=1.000, t=0.44s)** | **hin (p=0.999, t=7.64s)** | **hin (p=0.994, t=6.88s)** |
| labeled/hi_3.mp3 | hi | **hi: Hindi (p=0.986, t=0.51s)** | **hin (p=0.999, t=8.37s)** | **hin (p=0.992, t=7.44s)** |
| labeled/ja_1.mp3 | ja | **ja: Japanese (p=1.000, t=0.48s)** | **jpn (p=1.000, t=8.37s)** | **jpn (p=0.999, t=7.12s)** |
| labeled/ja_2.mp3 | ja | **ja: Japanese (p=1.000, t=0.49s)** | **jpn (p=1.000, t=7.79s)** | **jpn (p=0.998, t=6.74s)** |
| labeled/ja_3.mp3 | ja | **ja: Japanese (p=1.000, t=0.51s)** | **jpn (p=1.000, t=8.44s)** | **jpn (p=0.998, t=7.24s)** |
| labeled/kn_1.mp3 | kn | **kn: Kannada (p=1.000, t=0.56s)** | **kan (p=1.000, t=8.62s)** | **kan (p=0.999, t=7.19s)** |
| labeled/kn_2.mp3 | kn | **kn: Kannada (p=1.000, t=0.47s)** | **kan (p=1.000, t=7.71s)** | **kan (p=0.998, t=6.95s)** |
| labeled/kn_3.mp3 | kn | **kn: Kannada (p=1.000, t=0.48s)** | **kan (p=1.000, t=9.77s)** | **kan (p=0.998, t=7.44s)** |
| labeled/ko_1.mp3 | ko | **ko: Korean (p=1.000, t=0.43s)** | **kor (p=1.000, t=8.33s)** | **kor (p=1.000, t=6.71s)** |
| labeled/ko_2.mp3 | ko | **ko: Korean (p=1.000, t=0.41s)** | **kor (p=1.000, t=6.94s)** | **kor (p=0.999, t=6.19s)** |
| labeled/ko_3.mp3 | ko | **ko: Korean (p=1.000, t=0.44s)** | **kor (p=1.000, t=9.83s)** | **kor (p=0.999, t=6.32s)** |
| labeled/ml_1.mp3 | ml | **ml: Malayalam (p=1.000, t=0.49s)** | **mal (p=1.000, t=13.01s)** | **mal (p=0.999, t=7.17s)** |
| labeled/ml_2.mp3 | ml | **ml: Malayalam (p=1.000, t=0.42s)** | **mal (p=1.000, t=13.72s)** | **mal (p=0.999, t=6.13s)** |
| labeled/ml_3.mp3 | ml | **ml: Malayalam (p=1.000, t=0.47s)** | **mal (p=1.000, t=14.77s)** | **mal (p=0.999, t=6.82s)** |
| labeled/ta_1.mp3 | ta | **ta: Tamil (p=1.000, t=0.48s)** | **tam (p=0.999, t=15.48s)** | **tam (p=0.999, t=7.10s)** |
| labeled/ta_2.mp3 | ta | **ta: Tamil (p=1.000, t=0.46s)** | **tam (p=0.999, t=13.96s)** | **tam (p=0.998, t=7.01s)** |
| labeled/ta_3.mp3 | ta | **ta: Tamil (p=1.000, t=0.52s)** | **tam (p=1.000, t=15.43s)** | **tam (p=0.999, t=7.47s)** |
| labeled/te_1.mp3 | te | **te: Telugu (p=0.999, t=0.52s)** | **tel (p=1.000, t=14.70s)** | **tel (p=0.998, t=6.93s)** |
| labeled/te_2.mp3 | te | **te: Telugu (p=1.000, t=0.49s)** | **tel (p=1.000, t=12.91s)** | **tel (p=0.998, t=6.76s)** |
| labeled/te_3.mp3 | te | **te: Telugu (p=1.000, t=0.52s)** | **tel (p=1.000, t=12.59s)** | **tel (p=0.998, t=7.08s)** |

## Aggregate metrics

| Model | Min (s) | Mean (s) | Max (s) | Avg confidence |
|---|---|---|---|---|
| speechbrain/lang-id-voxlingua107-ecapa | 0.375 | 0.458 | 0.569 | 0.980 |
| facebook/mms-lid-256 | 6.939 | 12.454 | 29.581 | 0.999 |
| facebook/mms-lid-1024 | 5.700 | 8.745 | 24.082 | 0.998 |
