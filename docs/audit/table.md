| Method | Episode mean / median (s) | Step median / p95 (s) | Speedup [95% CI] | Peak allocated GiB | Success | State distance |
|---|---:|---:|---:|---:|---:|---:|
| `full` | 12.830 / 16.160 | 8.123 / 9.044 | 1.00× [1.00, 1.00] | 8.83 | 48.8% (293/600) | 57.3 |
| `few150` | 6.571 / 7.994 | 4.004 / 4.363 | 1.95× [1.86, 2.02] | 4.53 | 46.7% (280/600) | 61.9 |
| `online:k1000:m60` | 3.035 / 3.719 | 1.863 / 1.939 | 4.23× [4.16, 4.30] | 8.21 | 41.5% (249/600) | 63.8 |
| `norefg:m60` | 2.769 / 3.131 | 1.568 / 1.621 | 4.63× [4.35, 4.88] | 1.87 | 36.2% (217/600) | 68.4 |
| `refg:m60` | 2.715 / 3.294 | 1.657 / 1.759 | 4.72× [4.64, 4.81] | 1.87 | 42.7% (256/600) | 63.5 |
| `hybrid:k1000:m90-45` | 2.673 / 3.303 | 1.662 / 1.804 | 4.80× [4.73, 4.87] | 2.70 | 44.3% (266/600) | 60.4 |

Speedup = full mean episode planning time / method mean episode planning time.
95% CI uses the original paired task bootstrap (5,000 resamples, seed 0).
MiB fields are converted to GiB by dividing by 1024. Simulator time is excluded.
