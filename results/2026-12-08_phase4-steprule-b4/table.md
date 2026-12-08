4-bit test PSNR (dB), 20 DIV2K crops; hyperparameters picked per K on 5 validation images

| start | rule | K=5 | K=20 | K=100 | K=500 |
|---|---|---|---|---|---|
| random | adam | 17.48 | 21.73 | 24.56 | 25.02 |
| random | adam-cos | 16.89 | 21.94 | 24.74 | 25.37 |
| random | soft | 19.52 | 23.12 | 24.40 | 24.79 |
| net | adam | 22.26 | 23.45 | 24.71 | 25.13 |
| net | adam-cos | 22.44 | 23.65 | 24.91 | 25.50 |
| net | soft | 23.40 | 24.06 | 24.63 | 24.95 |
