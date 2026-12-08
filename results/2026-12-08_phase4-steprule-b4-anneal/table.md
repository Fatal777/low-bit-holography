4-bit test PSNR (dB), 20 DIV2K crops; hyperparameters picked per K on 5 validation images

| start | rule | K=5 | K=20 | K=100 | K=500 |
|---|---|---|---|---|---|
| random | anneal | 19.92 | 23.19 | 24.52 | 25.17 |
| random | soft | 19.52 | 23.12 | 24.40 | 24.79 |
| random | adam-cos | 16.89 | 21.94 | 24.74 | 25.37 |
| net | anneal | 22.90 | 24.42 | 25.18 | 25.61 |
| net | soft | 23.40 | 24.06 | 24.63 | 24.95 |
| net | adam-cos | 22.44 | 23.65 | 24.91 | 25.50 |
