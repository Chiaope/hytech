import pandas as pd
from artifact import ARTIFACTS, FEATS

def predict(df: pd.DataFrame) -> pd.DataFrame:
    """Return DataFrame[pred_y1, pred_y3, pred_y5] aligned to df.index."""
    scales = pd.DataFrame(
        [ARTIFACTS["ticker_stds"].get(tid, ARTIFACTS["global_std"]) for tid in df["ticker_id"]],
        index=df.index,
        columns=FEATS,
    )
    X = (df[FEATS].fillna(ARTIFACTS["medians"]) / scales).to_numpy()

    return pd.DataFrame(
        {
            "pred_y1": X @ ARTIFACTS["weights"]["y1"],
            "pred_y3": X @ ARTIFACTS["weights"]["y3"],
            "pred_y5": X @ ARTIFACTS["weights"]["y5"],
        },
        index=df.index,
    )