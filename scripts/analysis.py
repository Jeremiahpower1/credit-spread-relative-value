import pandas as pd
from scipy.stats import linregress


def fit_regression(df: pd.DataFrame):
    """OLS regression of EU-HY on US-HY. Returns slope, intercept, r_squared, p_value, std_err."""
    x = df["US-HY"].values
    y = df["EU-HY"].values
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    return slope, intercept, r_value ** 2, p_value, std_err


def get_residuals(df: pd.DataFrame, slope: float, intercept: float) -> pd.Series:
    """
    Residuals from the regression line.
    Positive = EU rich to US, negative = EU cheap to US.
    """
    predicted = slope * df["US-HY"] + intercept
    return (df["EU-HY"] - predicted).rename("residuals")


def get_percentile(series: pd.Series) -> float:
    """Percentile rank of the latest value within the full history."""
    return round((series < series.iloc[-1]).mean() * 100, 1)


def get_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summary table of latest level, mean, vs mean, and percentile rank for US-HY, EU-HY, and the residual."""
    slope, intercept, *_ = fit_regression(df)
    residuals = get_residuals(df, slope, intercept)

    latest = [df["US-HY"].iloc[-1], df["EU-HY"].iloc[-1], residuals.iloc[-1]]
    means  = [df["US-HY"].mean(),    df["EU-HY"].mean(),    0.0]
    vs_mean = [lat - m for lat, m in zip(latest, means)]

    return pd.DataFrame({
        "Latest (bps)":  latest,
        "Mean (bps)":    means,
        "vs Mean (bps)": vs_mean,
        "Percentile":    [get_percentile(df["US-HY"]), get_percentile(df["EU-HY"]), get_percentile(residuals)],
    }, index=["US HY OAS", "EU HY OAS", "EU/US Residual"]).round(1)