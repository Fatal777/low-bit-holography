2-bit test PSNR (dB), 20 DIV2K crops; hyperparameters picked per K on 5 validation images

| start | rule | K=5 | K=20 | K=100 | K=500 |
|---|---|---|---|---|---|
| random | adam | 13.41 | 15.35 | 20.77 | 22.24 |
| random | adam-cos | 14.22 | 16.54 | 21.93 | 23.63 |
| random | soft | 15.54 | 20.69 | 22.67 | 23.17 |
| net | adam | 15.88 | 17.57 | 21.75 | 22.34 |
| net | adam-cos | 15.86 | 17.99 | 22.73 | 23.96 |
| net | soft | 19.09 | 22.20 | 23.02 | 23.34 |
