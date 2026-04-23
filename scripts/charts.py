import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from pathlib import Path
from scipy import stats
 
from analysis import fit_regression, get_residuals, get_percentile
 
sns.set_style("darkgrid")
sns.set_context("paper")
 
DATA_PATH = Path(__file__).parent.parent / "data" / "processed" / "merged.csv"
df = pd.read_csv(DATA_PATH, parse_dates=["date"])
 
COLORS = {"us": "#EF553B", "eu": "#636EFA"}
 
 
def plot_spread_series(df: pd.DataFrame):
    """Line plot of US HY and EU HY OAS over time."""
    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
 
    sns.lineplot(data=df, x="date", y="US-HY", color=COLORS["us"], linewidth=1.25, label="US High Yield", ax=ax)
    sns.lineplot(data=df, x="date", y="EU-HY", color=COLORS["eu"], linewidth=1.25, label="Euro High Yield", ax=ax)
 
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="white",
              framealpha=1, fancybox=False, fontsize=8)
    ax.margins(x=0.01)
    ax.set_title("US vs Euro High Yield OAS", pad=10)
    ax.set_ylabel("Option-Adjusted Spread (bps)")
    ax.set_xlabel("")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    sns.despine(left=True)
 
    plt.tight_layout()
    plt.show()
 
 
def plot_spread_scatter(df: pd.DataFrame):
    """
    Scatter plot of EU-HY vs US-HY with regression line,
    95% prediction interval, and stats annotation.
    """
    slope, intercept, r_squared, _, std_err = fit_regression(df)
 
    x = df["US-HY"].values
    y = df["EU-HY"].values
    n = len(x)
 
    x_range = np.linspace(x.min(), x.max(), 300)
    y_range = slope * x_range + intercept
 
    # 95% prediction interval
    x_mean = x.mean()
    s_res = np.sqrt(np.sum((y - (slope * x + intercept)) ** 2) / (n - 2))
    t_crit = stats.t.ppf(0.975, df=n - 2)
    se_pred = s_res * np.sqrt(1 + 1/n + (x_range - x_mean)**2 / np.sum((x - x_mean)**2))
    pi_upper = y_range + t_crit * se_pred
    pi_lower = y_range - t_crit * se_pred
 
    rmse = np.sqrt(np.mean((y - (slope * x + intercept)) ** 2))
    latest_us, latest_eu = x[-1], y[-1]
    fair_value_eu = slope * latest_us + intercept
 
    df = df.copy()
    if "Year" not in df.columns:
        df["Year"] = df["date"].dt.year
 
    current_year = df["Year"].iloc[-1]
    unique_years = sorted(df["Year"].unique())
    year_color_map = dict(zip(unique_years, sns.color_palette("husl", len(unique_years))))
    star_color = year_color_map.get(current_year, "red")
 
    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
 
    sns.scatterplot(data=df, x="US-HY", y="EU-HY", hue="Year",
                    palette=year_color_map, s=20, alpha=0.9, ax=ax)
    ax.plot(x_range, y_range, color=COLORS["eu"], linewidth=1.25, label="Fair Value Line")
    ax.fill_between(x_range, pi_lower, pi_upper, color=COLORS["eu"], alpha=0.1, label="95% Confidence Interval")
    ax.scatter(latest_us, latest_eu, color=star_color, s=200, zorder=5,
               marker="*", edgecolor="white", label=f"Latest Value ({current_year})")
 
    op_sign = "-" if intercept < 0 else "+"
    stats_text = (f"y = {slope:.2f}x {op_sign} {abs(intercept):.2f}\n"
                  f"R²: {r_squared:.2f}\n"
                  f"RMSE: {rmse:.2f}")
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=8,
            verticalalignment="top", color="black",
            bbox=dict(facecolor="white", edgecolor="white", alpha=1, boxstyle="square"))
 
    handles, labels = ax.get_legend_handles_labels()
    filtered = [(h, lbl) for h, lbl in zip(handles, labels) if lbl.isdigit() or "Latest Value" in lbl or "Prediction" in lbl]
    ax.legend(*zip(*filtered), title="Observation Year", loc="lower right", frameon=True,
              facecolor="white", edgecolor="white", fontsize=8, title_fontsize=8,
              framealpha=1, fancybox=False)
 
    ax.set_title("EU/US High Yield OAS: Regression Analysis", pad=10)
    ax.set_xlabel("US High Yield OAS (bps)")
    ax.set_ylabel("Euro High Yield OAS (bps)")
 
    plt.tight_layout()
    plt.show()
 
    print(f"Given US HY OAS of {latest_us:.2f} bps, implied EU HY fair value is {fair_value_eu:.2f} bps.")
 
 
def plot_residual_series(df: pd.DataFrame):
    """Line plot of regression residuals over time with rich/cheap print statement."""
    slope, intercept, *_ = fit_regression(df)
    residuals = get_residuals(df, slope, intercept)
 
    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
 
    ax.axhline(0, color="red", linestyle="--", linewidth=1.25,label="Fair Value", alpha=0.4, zorder=1)
    sns.lineplot(x=df["date"], y=residuals, color=COLORS["eu"], linewidth=1.25,
                 label="EU/US Residual", ax=ax, zorder=2)
 
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="white",
              framealpha=1, fancybox=False, fontsize=8)
    ax.margins(x=0.01)
    ax.set_title("EU/US High Yield OAS: Regression Residuals", pad=10)
    ax.set_ylabel("Residual (bps)")
    ax.set_xlabel("")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    sns.despine(left=True)
 
    plt.tight_layout()
    plt.show()
 
    current_residual = residuals.iloc[-1]
    rv_status = "Rich" if current_residual < 0 else "Cheap"
    print(f"EU HY is trading {abs(current_residual):.1f} bps {rv_status} relative to US-implied fair value.")
 
 
def plot_residual_distribution(df: pd.DataFrame):
    """Empirical CDF of regression residuals with current value annotation."""
    slope, intercept, *_ = fit_regression(df)
    residuals = get_residuals(df, slope, intercept)
    latest_val = residuals.iloc[-1]
    percentile = get_percentile(residuals)
 
    sorted_resid = np.sort(residuals)
    cdf = np.arange(1, len(sorted_resid) + 1) / len(sorted_resid)
 
    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
 
    ax.plot(sorted_resid, cdf, color=COLORS["eu"], linewidth=1.25, label="Empirical CDF")
 
    for level, label in [(0.10, "10th"), (0.25, "25th"), (0.75, "75th"), (0.90, "90th")]:
        ax.axhline(level, color="grey", linestyle="--", linewidth=0.75, alpha=0.5)
        ax.text(sorted_resid[-1], level + 0.01, label, fontsize=7, color="grey", ha="right")
 
    ax.axvline(latest_val, color=COLORS["us"], linestyle=":", linewidth=1.25,
               label=f"Latest: {latest_val:.1f} bps ({int(percentile)}nd pct)")
 
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="white",
              framealpha=1, fancybox=False, fontsize=8)
    ax.set_title("EU/US High Yield OAS: Residual Distribution (Empirical CDF)", pad=10)
    ax.set_xlabel("Residual (bps)")
    ax.set_ylabel("Cumulative Probability")
    sns.despine(left=True)
 
    plt.tight_layout()
    plt.show()