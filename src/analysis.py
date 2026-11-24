"""Analysis and chart functions shared by the notebook and the Streamlit app."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
STORE_WEEKLY = ROOT / "data" / "processed" / "store_weekly_sales.csv"
DEPARTMENTS = ROOT / "data" / "processed" / "department_sales.csv"

ECONOMIC = ["Temperature", "Fuel_Price", "CPI", "Unemployment"]
HOLIDAY_ORDER = ["Super Bowl", "Labor Day", "Thanksgiving", "Christmas", "No holiday"]
TYPE_COLORS = {"A": "#0f2a44", "B": "#3d6d99", "C": "#9ecae1"}
NAVY, BLUE, RED = "#0f2a44", "#3d6d99", "#b2182b"

sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------- loading


def load_store_weekly(path=STORE_WEEKLY) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"], keep_default_na=False, na_values=[""])
    # Sales index: a week's sales divided by that store's own average week.
    # It lets small and large stores be compared on the same scale.
    df["Sales_Index"] = df["Weekly_Sales"] / df.groupby("Store")["Weekly_Sales"].transform("mean")
    return df


def load_departments(path=DEPARTMENTS) -> pd.DataFrame:
    return pd.read_csv(path)


def millions(x, _=None):
    return f"${x / 1e6:,.0f}M"


# ---------------------------------------------------------------- data quality


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    miss = df.isna().sum()
    out = pd.DataFrame({"missing": miss, "missing_%": (miss / len(df) * 100).round(1)})
    return out[out["missing"] > 0]


def flag_outliers(df: pd.DataFrame, k: float = 1.5) -> pd.Series:
    """True for store-weeks outside k * IQR of that store's own weekly sales."""
    g = df.groupby("Store")["Weekly_Sales"]
    q1, q3 = g.transform(lambda s: s.quantile(0.25)), g.transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    return (df["Weekly_Sales"] < q1 - k * iqr) | (df["Weekly_Sales"] > q3 + k * iqr)


# ---------------------------------------------------------------- summaries


def store_type_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("Type")
    out = pd.DataFrame(
        {
            "stores": g["Store"].nunique(),
            "avg_size_sqft": g["Size"].mean().round(0),
            "avg_weekly_sales": g["Weekly_Sales"].mean().round(0),
            "share_of_sales_%": (g["Weekly_Sales"].sum() / df["Weekly_Sales"].sum() * 100).round(1),
        }
    )
    out["sales_per_sqft"] = (out["avg_weekly_sales"] / out["avg_size_sqft"]).round(2)
    return out.reset_index()


def store_ranking(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby(["Store", "Type", "Size"])["Weekly_Sales"]
        .agg(total_sales="sum", avg_weekly_sales="mean", weekly_std="std")
        .reset_index()
    )
    out["volatility_%"] = (out["weekly_std"] / out["avg_weekly_sales"] * 100).round(1)
    out = out.drop(columns="weekly_std").sort_values("total_sales", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out.round(0)


def holiday_effect(df: pd.DataFrame) -> pd.DataFrame:
    """Average sales index in each holiday week compared with normal weeks."""
    g = df.groupby("Holiday")["Sales_Index"]
    out = pd.DataFrame({"store_weeks": g.size(), "sales_vs_store_average_%": ((g.mean() - 1) * 100).round(1)})
    return out.reindex([h for h in HOLIDAY_ORDER if h in out.index]).reset_index()


def holiday_ttest(df: pd.DataFrame, column: str = "Weekly_Sales"):
    """Welch t-test of holiday weeks against non-holiday weeks."""
    h = df.loc[df["IsHoliday"], column].dropna()
    n = df.loc[~df["IsHoliday"], column].dropna()
    t, p = stats.ttest_ind(h, n, equal_var=False)
    return {"holiday_mean": h.mean(), "non_holiday_mean": n.mean(), "t_statistic": t, "p_value": p}


def driver_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Correlation of sales with each factor, raw and within-store."""
    raw = df[["Weekly_Sales", "Size", *ECONOMIC, "Total_MarkDown"]].corr()["Weekly_Sales"]
    within = df[["Sales_Index", *ECONOMIC]].corr()["Sales_Index"]
    md = df.dropna(subset=["Total_MarkDown"]).copy()
    md["MarkDown_Index"] = md["Total_MarkDown"] / md.groupby("Store")["Total_MarkDown"].transform("mean")
    within["Total_MarkDown"] = md[["Sales_Index", "MarkDown_Index"]].corr().iloc[0, 1]
    within["Size"] = np.nan  # size does not change within a store
    out = pd.DataFrame({"across_all_store_weeks": raw, "within_each_store": within}).drop(index="Weekly_Sales")
    out = out.reindex(["Size", "Total_MarkDown", *ECONOMIC])
    return out.round(3).reset_index(names="factor")


def top_weeks(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    total = df.groupby(["Date", "Holiday"])["Weekly_Sales"].sum().reset_index()
    return total.sort_values("Weekly_Sales", ascending=False).head(n).reset_index(drop=True)


def department_summary(dept: pd.DataFrame, stores: list[int] | None = None) -> pd.DataFrame:
    d = dept if stores is None else dept[dept["Store"].isin(stores)]
    out = d.groupby("Dept").agg(
        total_sales=("Total_Sales", "sum"),
        stores=("Store", "nunique"),
        negative_weeks=("Negative_Weeks", "sum"),
    )
    out["share_%"] = (out["total_sales"] / out["total_sales"].sum() * 100).round(2)
    out["total_sales"] = out["total_sales"].round(0)
    return out.sort_values("total_sales", ascending=False).reset_index()


# ---------------------------------------------------------------- charts


def _finish(ax, title):
    ax.set_title(title, fontsize=13, loc="left", fontweight="bold")
    sns.despine(ax=ax)
    ax.figure.tight_layout()
    return ax.figure


def plot_sales_over_time(df: pd.DataFrame):
    total = df.groupby("Date")["Weekly_Sales"].sum()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(total.index, total.values, color=BLUE, linewidth=1.6)
    hol = df[df["IsHoliday"]].groupby(["Date", "Holiday"])["Weekly_Sales"].sum().reset_index()
    markers = {"Super Bowl": "o", "Labor Day": "s", "Thanksgiving": "^", "Christmas": "D"}
    for name, part in hol.groupby("Holiday"):
        ax.scatter(part["Date"], part["Weekly_Sales"], marker=markers.get(name, "o"), s=45,
                   color=RED, zorder=3, label=f"{name} week")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(millions))
    ax.set_ylabel("Total weekly sales, all stores")
    ax.set_xlabel("")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    return _finish(ax, "Weekly sales across all 45 stores")


def plot_monthly_heatmap(df: pd.DataFrame):
    m = df.groupby(["Year", "Month"])["Weekly_Sales"].mean().unstack() / 1e6
    fig, ax = plt.subplots(figsize=(10, 2.8))
    sns.heatmap(m, annot=True, fmt=".2f", cmap="Blues", linewidths=1,
                cbar_kws={"label": "Avg weekly sales per store ($M)"}, ax=ax)
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][: m.shape[1]])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Average weekly sales per store by month", fontsize=13, loc="left", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_size_vs_sales(df: pd.DataFrame):
    s = df.groupby(["Store", "Type", "Size"])["Weekly_Sales"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(data=s, x="Size", y="Weekly_Sales", hue="Type", palette=TYPE_COLORS,
                    hue_order=["A", "B", "C"], s=80, edgecolor="white", ax=ax)
    r = s[["Size", "Weekly_Sales"]].corr().iloc[0, 1]
    ax.text(0.02, 0.95, f"r = {r:.2f} (store averages)", transform=ax.transAxes, fontsize=12, va="top")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x / 1e6:.2f}M"))
    ax.set_xlabel("Store size (sq ft)")
    ax.set_ylabel("Average weekly sales")
    ax.legend(title="Store type", frameon=False)
    return _finish(ax, "Store size vs average weekly sales (one dot per store)")


def plot_sales_by_type(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=df, x="Type", y="Weekly_Sales", order=["A", "B", "C"], hue="Type",
                palette=TYPE_COLORS, legend=False, fliersize=2, width=0.55, ax=ax)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x / 1e6:.1f}M"))
    ax.set_xlabel("Store type")
    ax.set_ylabel("Weekly sales per store")
    return _finish(ax, "Weekly sales by store type")


def plot_holiday_effect(df: pd.DataFrame):
    h = holiday_effect(df)
    h = h[h["Holiday"] != "No holiday"]
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = [RED if v < 0 else BLUE for v in h["sales_vs_store_average_%"]]
    ax.barh(h["Holiday"], h["sales_vs_store_average_%"], color=colors)
    for y, v in enumerate(h["sales_vs_store_average_%"]):
        ax.text(v + (1 if v >= 0 else -1), y, f"{v:+.1f}%", va="center",
                ha="left" if v >= 0 else "right", fontsize=11)
    ax.axvline(0, color="#555", linewidth=1)
    ax.invert_yaxis()
    lo, hi = h["sales_vs_store_average_%"].min(), h["sales_vs_store_average_%"].max()
    ax.set_xlim(min(lo, 0) - 8, hi + 8)
    ax.set_xlabel("Sales compared with the store's average week")
    return _finish(ax, "Sales in flagged holiday weeks")


def plot_driver_correlations(df: pd.DataFrame):
    c = driver_correlations(df).set_index("factor")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.heatmap(c, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, linewidths=1, ax=ax)
    ax.set_xticklabels(["Across all store-weeks", "Within each store"], rotation=0)
    ax.set_ylabel("")
    ax.set_title("Correlation with weekly sales", fontsize=13, loc="left", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_top_departments(dept: pd.DataFrame, n: int = 10):
    d = department_summary(dept).head(n)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(d["Dept"].astype(str), d["total_sales"], color=BLUE)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(millions))
    ax.set_xlabel("Total sales")
    ax.set_ylabel("Department")
    return _finish(ax, f"Top {n} departments by total sales")
