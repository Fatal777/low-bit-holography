1-bit, F time-multiplexed frames, test PSNR (dB) on 20 DIV2K crops, 300 flip steps

| method | F=1 | F=2 | F=4 | F=8 |
|---|---|---|---|---|
| joint anneal (500 steps) | 20.56 | 25.09 | 26.04 | 25.91 |
| joint flips | 15.02 | 19.42 | 22.10 | 23.76 |
| independent flips | 15.02 | 17.24 | 19.25 | 20.86 |
| continuous TM (no bit limit) | 25.19 | 27.28 | 27.47 | 27.07 |
| continuous TM rounded to 1 bit | 11.83 | 12.78 | 13.10 | 13.17 |
| real-field TM (from anneal) | 23.44 | 27.43 | 28.28 | 28.08 |
