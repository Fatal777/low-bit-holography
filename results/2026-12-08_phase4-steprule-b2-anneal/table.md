2-bit test PSNR (dB), 20 DIV2K crops; hyperparameters picked per K on 5 validation images

| start | rule | K=5 | K=20 | K=100 | K=500 |
|---|---|---|---|---|---|
| random | anneal | 17.59 | 21.71 | 23.74 | 24.61 |
| random | soft | 16.23 | 20.86 | 22.67 | 23.17 |
| random | adam-cos | 14.22 | 16.54 | 21.93 | 23.63 |
| net | anneal | 18.97 | 23.19 | 24.36 | 24.87 |
| net | soft | 19.18 | 22.26 | 23.10 | 23.25 |
| net | adam-cos | 15.86 | 17.99 | 22.73 | 23.96 |
