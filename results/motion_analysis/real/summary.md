# Motion-bin results (real)

Bursts: 31. Bin edges on measured drift (px): [12.77, 37.82]. Fixed gain 2.7, same cube, reference and aligner for every method.

| bin | n | drift px | PSNR naive | PSNR aligned | PSNR TAA | SSIM naive | SSIM aligned | SSIM TAA |
|---|---|---|---|---|---|---|---|---|
| slow | 10 | 3.0 to 6.5 | 15.02 | 15.49 | 15.45 | 0.330 | 0.437 | 0.381 |
| medium | 11 | 18.7 to 32.0 | 14.46 | 15.26 | 15.26 | 0.293 | 0.395 | 0.325 |
| fast | 10 | 48.9 to 56.4 | 13.59 | 14.64 | 14.93 | 0.296 | 0.361 | 0.269 |

TAA minus aligned, mean over bursts in the bin (bootstrap 95% interval when n >= 3):

| bin | n | PSNR dB | SSIM |
|---|---|---|---|
| slow | 10 | -0.04 [-0.26, +0.12] | -0.056 [-0.085, -0.033] |
| medium | 11 | +0.00 [-0.36, +0.34] | -0.070 [-0.092, -0.049] |
| fast | 10 | +0.29 [-0.39, +0.95] | -0.092 [-0.118, -0.063] |

Bursts whose motion estimate has a low correlation peak (< 0.05), so their bin may be off: [('attic', 0), ('attic', 1), ('barbershop', 1), ('bath', 1), ('bathroom1', 1), ('bathroom3', 1), ('bathroom4', 1), ('bathroom5', 1), ('bathtime', 1), ('bedroom2', 1), ('cocina-ii', 1), ('cozykitchen', 0), ('designer-bedroom', 1), ('diner', 0), ('domestic-office-table', 1), ('interior-scene', 1), ('kitchen1', 1), ('kitchen3', 0), ('kitchenpack', 0), ('lazienka', 0), ('mesa-concept', 0), ('simplekitchen', 1), ('staircase', 0), ('stone-shower', 0), ('ultramodern', 0), ('wooden-staircase', 0)]
