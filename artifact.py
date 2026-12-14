import numpy as np
import pandas as pd
from scipy.stats import spearmanr

FEATS = ["fea039", "fea050"]
TARGETS = ["y1", "y3", "y5"]


def _per_ticker_mean_ic(df_eval: pd.DataFrame, pred_col: str, target_col: str, min_obs: int = 20) -> float:
    ics = []
    for _, g in df_eval.groupby("ticker_id"):
        sub = g[[pred_col, target_col]].dropna()
        if len(sub) < min_obs or sub[pred_col].nunique() < 2 or sub[target_col].nunique() < 2:
            continue
        ic, _ = spearmanr(sub[pred_col], sub[target_col])
        if not np.isnan(ic):
            ics.append(ic)
    return float(np.mean(ics))


def fit_artifacts(train_df: pd.DataFrame) -> dict:
    """Fit medians, per-ticker static stds, and IC weights strictly on development.parquet."""
    medians = train_df[FEATS].median()
    global_std = train_df[FEATS].std().replace(0, 1.0)
    ticker_stds = (
        train_df.groupby("ticker_id")[FEATS]
        .std()
        .replace(0, np.nan)
        .fillna(global_std)
    )
    weights = {
        t: np.array([_per_ticker_mean_ic(train_df, f, t, min_obs=20) for f in FEATS], dtype=float)
        for t in TARGETS
    }
    return {
        "medians": medians,
        "global_std": global_std,
        "ticker_stds": ticker_stds.to_dict("index"),
        "weights": weights,
    }


ARTIFACTS = fit_artifacts(pd.read_parquet("development.parquet"))