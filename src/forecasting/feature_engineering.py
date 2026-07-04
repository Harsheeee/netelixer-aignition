"""Feature engineering — prepare forecast-ready aggregated data."""

import pandas as pd


def prepare_forecast_input(df: pd.DataFrame, grain: str = "channel") -> pd.DataFrame:
    """
    Aggregate the unified daily data to weekly granularity per grain.

    Parameters
    ----------
    df : pd.DataFrame
        Unified harmonized DataFrame with daily rows.
    grain : str
        One of "channel", "campaign_type", "campaign".

    Returns
    -------
    pd.DataFrame
        Weekly-aggregated data suitable for Prophet / XGBoost training.
    """
    group_keys = {
        "channel":       ["channel"],
        "campaign_type": ["channel", "campaign_type"],
        "campaign":      ["channel", "campaign_id", "campaign_name"],
    }[grain]

    df = df.copy()
    df["week"] = df["date"].dt.to_period("W").apply(lambda r: r.start_time)

    result = (
        df.groupby(group_keys + ["week"])
        .agg(
            spend=("spend", "sum"),
            revenue=("revenue", "sum"),
            clicks=("clicks", "sum"),
            impressions=("impressions", "sum"),
            conversions=("conversions", "sum"),
        )
        .reset_index()
    )

    # Apply 4-week rolling average smoothing specifically to Bing to mitigate zero-inflation
    bing_mask = result["channel"] == "Bing"
    if bing_mask.any():
        for col in ["spend", "revenue", "clicks", "impressions", "conversions"]:
            result.loc[bing_mask, col] = result.loc[bing_mask, col].rolling(4, min_periods=1).mean()

    # Derived metrics
    result["roas"] = result["revenue"] / result["spend"].replace(0, pd.NA)
    result["cpc"] = result["spend"] / result["clicks"].replace(0, pd.NA)
    result["cvr"] = result["conversions"] / result["clicks"].replace(0, pd.NA)
    
    result[["roas", "cpc", "cvr"]] = result[["roas", "cpc", "cvr"]].fillna(0)

    return result
