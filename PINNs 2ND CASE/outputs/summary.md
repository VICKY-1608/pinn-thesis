# Damage identification summary

Severity and width are `predicted / true`. Width = FWHM in units of L (`≥` = cut off by the end of the evaluated range). Detection threshold 5 %.

| case | noise | method | damage_at | found | location_error | severity_pred_true | width_pred_true | false_alarms | background_max_abs_d | d_rmse | train_min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| healthy | 1.0% | PINN | – | – | – | – | – | 1 (0 near support) | 0.132 | 0.043 | 11.0 |
| healthy | 1.0% | Baseline | – | – | – | – | – | 1 (1 near support) | 1.468 | 0.185 |  |
| healthy | 0.3% | PINN | – | – | – | – | – | 0 (0 near support) | 0.190 | 0.061 | 3.7 |
| healthy | 0.3% | Baseline | – | – | – | – | – | 1 (1 near support) | 0.220 | 0.034 |  |
| healthy | 0.0% | PINN | – | – | – | – | – | 0 (0 near support) | 0.025 | 0.004 | 3.0 |
| healthy | 0.0% | Baseline | – | – | – | – | – | 0 (0 near support) | 0.002 | 0.001 |  |
| mid10 | 1.0% | PINN | 0.5 | missed | – | – | – | 0 (0 near support) | 0.029 | 0.026 | 9.3 |
| mid10 | 1.0% | Baseline | 0.5 | missed | – | – | – | 1 (1 near support) | 3.242 | 0.366 |  |
| mid10 | 0.3% | PINN | 0.5 | missed | – | – | – | 0 (0 near support) | 0.156 | 0.046 | 2.7 |
| mid10 | 0.3% | Baseline | 0.5 | missed | – | – | – | 0 (0 near support) | 0.520 | 0.077 |  |
| mid10 | 0.0% | PINN | 0.5 | missed | – | – | – | 0 (0 near support) | 0.094 | 0.036 | 3.0 |
| mid10 | 0.0% | Baseline | 0.5 | missed | – | – | – | 0 (0 near support) | 0.192 | 0.045 |  |
| mid30 | 1.0% | PINN | 0.5 | yes | 0.037 | 9% / 30% | 0.431 / 0.071 | 0 (0 near support) | 0.215 | 0.081 | 8.3 |
| mid30 | 1.0% | Baseline | 0.5 | yes | 0.062 | 9% / 30% | 0.448 / 0.071 | 1 (1 near support) | 5.941 | 0.571 |  |
| mid30 | 0.3% | PINN | 0.5 | yes | 0.011 | 11% / 30% | 0.299 / 0.071 | 0 (0 near support) | 0.089 | 0.055 | 2.7 |
| mid30 | 0.3% | Baseline | 0.5 | yes | 0.036 | 8% / 30% | 0.487 / 0.071 | 0 (0 near support) | 3.173 | 0.385 |  |
| mid30 | 0.0% | PINN | 0.5 | yes | 0.008 | 16% / 30% | 0.181 / 0.071 | 1 (1 near support) | 0.278 | 0.078 | 3.0 |
| mid30 | 0.0% | Baseline | 0.5 | yes | 0.012 | 12% / 30% | 0.260 / 0.071 | 2 (2 near support) | 0.251 | 0.074 |  |
| mid50 | 1.0% | PINN | 0.5 | yes | 0.002 | 19% / 50% | 0.347 / 0.071 | 0 (0 near support) | 0.242 | 0.121 | 10.4 |
| mid50 | 1.0% | Baseline | 0.5 | yes | 0.037 | 16% / 50% | 0.485 / 0.071 | 1 (1 near support) | 138.941 | 18.683 |  |
| mid50 | 0.3% | PINN | 0.5 | yes | 0.023 | 27% / 50% | 0.197 / 0.071 | 2 (2 near support) | 0.183 | 0.092 | 2.7 |
| mid50 | 0.3% | Baseline | 0.5 | yes | 0.012 | 23% / 50% | 0.262 / 0.071 | 1 (1 near support) | 1.380 | 0.180 |  |
| mid50 | 0.0% | PINN | 0.5 | yes | 0.010 | 34% / 50% | 0.149 / 0.071 | 1 (1 near support) | 0.169 | 0.076 | 2.9 |
| mid50 | 0.0% | Baseline | 0.5 | yes | 0.012 | 29% / 50% | 0.184 / 0.071 | 2 (0 near support) | 0.618 | 0.112 |  |
| support30 | 1.0% | PINN | 0.1 | yes | 0.042 | 9% / 30% | ≥0.314 / 0.071 | 1 (0 near support) | 0.156 | 0.069 | 10.1 |
| support30 | 1.0% | Baseline | 0.1 | missed | – | – | – | 1 (1 near support) | 0.132 | 0.077 |  |
| support30 | 0.3% | PINN | 0.1 | yes | 0.100 | 10% / 30% | ≥0.257 / 0.071 | 0 (0 near support) | 0.143 | 0.061 | 3.0 |
| support30 | 0.3% | Baseline | 0.1 | yes | 0.055 | 26% / 30% | ≥0.043 / 0.071 | 0 (0 near support) | 0.036 | 0.046 |  |
| support30 | 0.0% | PINN | 0.1 | yes | 0.100 | 47% / 30% | ≥0.087 / 0.071 | 0 (0 near support) | 0.473 | 0.094 | 3.0 |
| support30 | 0.0% | Baseline | 0.1 | yes | 0.055 | 34% / 30% | ≥0.044 / 0.071 | 0 (0 near support) | 0.102 | 0.048 |  |
| two | 1.0% | PINN | 0.3 | missed | – | – | – | 1 (0 near support) | 0.147 | 0.088 | 7.8 |
| two | 1.0% | PINN | 0.7 | yes | 0.029 | 11% / 20% | 0.200 / 0.071 |  |  |  |  |
| two | 1.0% | Baseline | 0.3 | yes | 0.059 | 13% / 30% | 0.268 / 0.071 | 2 (1 near support) | 5.762 | 0.539 |  |
| two | 1.0% | Baseline | 0.7 | missed | – | – | – |  |  |  |  |
| two | 0.3% | PINN | 0.3 | yes | 0.016 | 23% / 30% | 0.157 / 0.071 | 0 (0 near support) | 0.742 | 0.193 | 2.9 |
| two | 0.3% | PINN | 0.7 | yes | 0.002 | 11% / 20% | 0.215 / 0.071 |  |  |  |  |
| two | 0.3% | Baseline | 0.3 | yes | 0.034 | 17% / 30% | 0.214 / 0.071 | 1 (1 near support) | 7.483 | 0.744 |  |
| two | 0.3% | Baseline | 0.7 | yes | 0.059 | 13% / 20% | 0.183 / 0.071 |  |  |  |  |
| two | 0.0% | PINN | 0.3 | yes | 0.001 | 18% / 30% | 0.165 / 0.071 | 0 (0 near support) | 0.221 | 0.078 | 3.0 |
| two | 0.0% | PINN | 0.7 | yes | 0.002 | 10% / 20% | 0.205 / 0.071 |  |  |  |  |
| two | 0.0% | Baseline | 0.3 | yes | 0.059 | 14% / 30% | 0.241 / 0.071 | 0 (0 near support) | 1.404 | 0.206 |  |
| two | 0.0% | Baseline | 0.7 | yes | 0.059 | 10% / 20% | 0.208 / 0.071 |  |  |  |  |
