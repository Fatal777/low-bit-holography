Test set, 20 DIV2K crops, mean over images

| bits | method | PSNR (dB) | SSIM | saved PSNR (check) |
|---|---|---|---|---|
| 1 | STE network | 8.89 | 0.069 | 8.89 |
| 1 | mix network | 15.10 | 0.314 | 15.10 |
| 1 | Adam-STE, 500 steps | 8.58 | 0.031 | 8.58 |
| 1 | flip, 500 steps | 15.91 | 0.309 | 15.91 |
| 1 | anneal, 500 steps | 20.79 | 0.526 | 20.79 |
| 2 | STE network | 14.19 | 0.248 | 14.19 |
| 2 | mix network | 17.44 | 0.356 | 17.44 |
| 2 | Adam-STE, 500 steps | 23.64 | 0.649 | 23.63 |
| 2 | soft, 500 steps | 23.18 | 0.620 | 23.17 |
| 2 | anneal, 500 steps | 24.61 | 0.708 | 24.61 |
