# Time-Series Momentum in 25 Futures Markets

FRE-GY 7841 Hedge Fund Strategies — Team 3 course project, NYU Tandon, Fall 2026.

## Overview

This project tests whether a futures market's own past 12-month return predicts its next-month return. The sample covers 25 liquid futures contracts across four asset classes:

- 4 government bond futures
- 7 equity index futures
- 8 commodity futures
- 6 currency futures

Month-end prices run from **December 2004 to November 2026** (264 months). After the 12-month look-back used to build the signal, the return sample is **January 2006–November 2026** (251 months per market, 6,275 pooled market-month observations).

## Key results

The main pooled regression is

$$r_{i,t+1}=\alpha+\beta\cdot\operatorname{sign}\!\left(\frac{p_{i,t}}{p_{i,t-12}}-1\right)+u_{i,t+1},$$

where returns are decimal excess returns and the spliced month-end prices already reflect funding costs.

| Specification | β | OLS t(β) | Clustered t(β) | Clustered p(β) | R² |
|---|---:|---:|---:|---:|---:|
| Sign signal (main) | 0.001284 | 1.57 | 1.02 | 0.310 | 0.0395% |
| Skip magnitude: `p(t-1)/p(t-12)-1` | 0.000497 | 0.14 | 0.05 | 0.959 | 0.0003% |
| Sign, excluding 62 flagged outliers | 0.001098 | 1.53 | 0.94 | 0.346 | 0.0376% |
| Full magnitude: `p(t)/p(t-12)-1` | 0.001577 | 0.48 | 0.18 | 0.860 | 0.0037% |

Standard errors in the last three columns are clustered by return month (251 clusters).

Additional findings:

- Individually, 14 slopes are positive and 11 negative; none is significant at the 5% level, and the largest cross-asset R² is 1.35%.
- Six markets show first-order serial correlation in the sign-model residuals at the 5% level (Breusch–Godfrey test). After AR(1) GLS correction, their Durbin–Watson statistics are 1.95–2.01 and all six slopes remain insignificant.
- The midpoint structural-break test (split at June 2016) cannot reject stable slopes: change in slope −17.4 bp, p = 0.498; joint F = 0.46, p = 0.629.
- The full-return comparison with Moskowitz, Ooi and Pedersen (2012), Table 6, uses the paper's specification: their 1965–2009 sample reports β = 0.019, t = 3.57, R² = 0.6%; our 2006–2026 sample reports β = 0.00158, conventional t = 0.48, R² = 0.0037%.

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── momentum_test.py
├── Team3_Momentum.pptx
└── data
    ├── futData.xlsx
    ├── asset_results.csv
    ├── pooled_results.csv
    └── structural_break.csv
```

- `momentum_test.py`: reads the workbook, runs the regressions, and writes the three result CSVs.
- `data/futData.xlsx`: monthly spliced futures prices used to construct returns and signals.
- `data/asset_results.csv`: per-market OLS results for the sign, skip-magnitude, and full-magnitude specifications, including DW, Breusch–Godfrey, outlier counts, and AR(1) refits where applicable.
- `data/pooled_results.csv`: pooled OLS and month-clustered results.
- `data/structural_break.csv`: midpoint split and joint structural-break tests.
- `Team3_Momentum.pptx`: final presentation slides.

## Method

For each market $i$ and signal month $t$:

$$r_{i,t+1}=\frac{p_{i,t+1}}{p_{i,t}}-1,\qquad
s_{i,t}=\operatorname{sign}\!\left(\frac{p_{i,t}}{p_{i,t-12}}-1\right).$$

The script:

1. Runs an OLS regression for each market.
2. Computes Durbin–Watson and Breusch–Godfrey(1) statistics; when BG(1) p < 0.05, refits with AR(1) GLS and reports the corrected slope and DW.
3. Flags observations with absolute internally studentized residuals above 3.
4. Runs pooled OLS with conventional and month-clustered covariance estimates.
5. Tests a pre-specified midpoint split (June 2016) using an intercept-and-slope interaction model with month-clustered Wald tests.

## Reproducing the results

From the repository root:

```bash
python -m pip install -r requirements.txt
python momentum_test.py
```

The script reads `data/futData.xlsx` and rewrites `data/asset_results.csv`, `data/pooled_results.csv`, and `data/structural_break.csv`.

## Reference

Moskowitz, T. J., Ooi, Y. H., & Pedersen, L. H. (2012). Time series momentum. *Journal of Financial Economics*, 104(2), 228–250.
