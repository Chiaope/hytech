# Multi-Asset Daily Forward-Return Prediction Report

## 1. Data Overview & Exploratory Findings
`development.parquet` contains `7,975` rows × `104` columns across `29` `ticker_id`s, `5` `group_id`s, and `335` trading dates (`2025-07-01` to `2026-05-31`). Key structural findings from EDA:
- **Small-$N$, High-$P$ Panel:** With `29` assets, `335` dates, and `98` anonymized features (`fea001`–`fea098`), unregularized or complex models are prone to overfitting.
- **Staggered Ticker Histories:** Row counts per ticker range from `161` to `335` (median `287`), so evaluation must guard against tickers with short validation windows (`min_obs=20`).
- **Missingness & Target Outliers:** Targets (`y1`, `y3`, `y5`) have zero missing values and zero infinities, but exhibit severe left-tail outliers (`y1` min `-2.340` vs. 1st percentile `-0.0535`). Several features have high missingness (`fea035`: `51.1%`, `fea091`: `44.5%`, `fea009`: `37.3%`, `fea086`/`fea014`: `12.0%`), which can bias Spearman screening if not filtered out.

---

## 2. Validation Scheme & Lookahead-Bias Prevention
To mirror out-of-sample evaluation on a later-period private dataset:
- **Purged Expanding-Window Walk-Forward CV:** Sorted dates chronologically and constructed `3` expanding folds (`min_train_dates=150`) with a **`5`-trading-day purge gap (`gap=5`)** between training end and validation start:
  - **Fold 1:** Train `<= 2025-11-27` (`3,537` rows) | Val `2025-12-03..2026-01-27` (`1,346` rows, `29` tickers)
  - **Fold 2:** Train `<= 2026-01-27` (`4,996` rows) | Val `2026-02-02..2026-03-29` (`1,363` rows, `29` tickers)
  - **Fold 3:** Train `<= 2026-03-29` (`6,473` rows) | Val `2026-04-04..2026-05-31` (`1,368` rows, `29` tickers)
- **Why `gap=5`:** Because `y5` on training day $T$ uses prices up to $T + 5$, a 5-day gap guarantees zero label overlap between training and validation.
- **Zero-Lookahead Preprocessing & Screening:** All imputation medians, per-ticker scaling factors, feature screening, and IC weights are fit strictly inside each training fold (or `development.parquet` at final inference), never on validation or incoming test data.
- **Evaluation Metric:** Per-`ticker_id` time-series Spearman rank IC (`min_obs=20`, excluding constant series), summarized by `mean_ic`, `std_ic` (dispersion), and `pct_pos` (fraction of positive tickers).

---

## 3. Feature Selection, Regularization & Economic Interpretation
To avoid peeking at validation folds, feature screening was performed **strictly on Fold 1's training window (`<= 2025-11-27`)**, split into two chronological halves (`sub1`, `sub2`) to require sign consistency across time:
1. **Primary Reversal Cluster (`fea039`, `fea090`, `fea013`, `fea094`, `fea066`, `fea087`):**
   - Within-ticker correlations among these features are `0.73–0.95`.
   - Correlating them with lagged returns (`y1.shift(1)`, `y3.shift(3)`, `y5.shift(5)`) on Fold 1 train shows strong positive correlation with past 5-day returns (`fea094`: `0.695`, `fea090`: `0.570`, `fea039`: `0.527`).
   - Because `fea039` has negative IC with future returns (`-0.212` on `y1`, `-0.339` on `y3`, `-0.411` on `y5` in Fold 1 train), **`-fea039` captures short-term mean reversion (reversal)**—recent rallies tend to pull back, and recent selloffs tend to bounce.
2. **Orthogonal Signal (`fea050`):**
   - Screening the `52` low-missingness (`<= 5%`) features with `|corr with fea039| < 0.4` identified `fea050` (`corr_39 = 0.242`), alongside weaker candidates `fea040`, `fea032`, `fea061`, and `fea007`.
   - Unlike `fea039`, `fea050` has near-zero correlation with past returns (`0.012–0.067`), high autocorrelation (`0.9836`), and large asset-specific scale (`within_ticker_std = 112.69`, `between_ticker_std = 139.53`), indicating a slower-moving level/liquidity/flow-related factor.

---

## 4. Modeling Progression & Honest Out-of-Sample Evaluation

We chose a **pooled, sign-aligned IC-weighted linear model (`IC-wtd (2)`)** over `fea039` and `fea050`, scaling each feature by a **static per-ticker `std` fit on the training set** (with `global_std` fallback for unseen tickers).

### Why Simpler Rank-Preserving Models Beat Complex Alternatives
- **All-98 Pooled Ridge (`alpha=1000`):** Weak and unstable (`y1`: `0.045`, `y3`: `0.034`, `y5`: `-0.033` avg IC) due to noise drowning out signal and global `StandardScaler` mixing cross-ticker scales.
- **Causal Expanding Z-Score + Top-15 Ridge:** Degraded IC (`y5`: `-0.046` to `0.137`) because dividing slow-moving features (`autocorr ~0.93`) by a shifting expanding std distorts within-ticker time-series rankings.
- **Within-Ticker Fixed-Effects Ridge (`6` orthogonal features):** Even with per-ticker demeaning and static scaling, Ridge trailed simple blending (`y1`: `0.125–0.202`, `y3`: `0.232–0.290`, `y5`: `0.308–0.341`) due to sensitivity to MSE target outliers and linear collinearity.
- **`HistGradientBoostingRegressor` (`6` orthogonal features):** Performed worst (`0.010–0.120` across all horizons/folds) because tree splits cut across cross-ticker feature levels and overfit the small panel.

### Out-of-Sample Results Across Folds (`mean_ic (std_ic, pct_pos)`)

| Horizon | Model | Fold 1 | Fold 2 | Fold 3 | Avg Mean IC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`y1`** | `-fea039` alone | `0.2121 (0.146, 93%)` | `0.2061 (0.121, 96%)` | `0.2220 (0.133, 93%)` | `0.2134` |
| **`y1`** | **`IC-wtd (2)` (`fea039` + `fea050`)** | `0.2222 (0.156, 93%)` | `0.1968 (0.128, 89%)` | `0.2146 (0.129, 93%)` | `0.2112` |
| **`y3`** | `-fea039` alone | `0.2889 (0.201, 85%)` | `0.3242 (0.156, 100%)` | `0.3417 (0.160, 100%)` | `0.3183` |
| **`y3`** | **`IC-wtd (2)` (`fea039` + `fea050`)** | `0.3099 (0.220, 86%)` | `0.3121 (0.184, 89%)` | `0.3359 (0.161, 100%)` | `0.3193` |
| **`y5`** | `-fea039` alone | `0.3414 (0.236, 93%)` | `0.3620 (0.225, 89%)` | `0.4203 (0.176, 100%)` | `0.3746` |
| **`y5`** | **`IC-wtd (2)` (`fea039` + `fea050`)** | `0.3667 (0.251, 93%)` | `0.3624 (0.246, 89%)` | `0.4188 (0.185, 100%)` | `0.3826` |

**Why `IC-wtd (2)` (`fea039` + `fea050`) was selected:** It matches or beats `-fea039` alone at `y3` and `y5` (`0.319` and `0.383` avg IC, `86%–100%` positive tickers), incorporates two genuinely orthogonal signals without collinear sign-flipping, and learns horizon-specific weights purely from training-fold IC without hand-tuned hyperparameters.

---

## 5. Limitations
1. **Regime & Reversal Dependency:** Because the core driver is short-term mean reversion (`-fea039`), performance could weaken if the later-period private dataset enters a sustained trend-following regime.
2. **Stationary Per-Ticker Scaling Assumption:** `fea050` relies on static per-ticker `std` estimated on `development.parquet`. Large structural volatility shifts in the private period—or unseen `ticker_id`s falling back to `global_std`—may alter the relative weighting between `fea039` and `fea050`.
3. **Pooled Weights Across Heterogeneous Groups:** Fitting one global weight pair per horizon assumes the relative strength of `fea039` and `fea050` is similar across all `5` `group_id`s rather than group-specific.
