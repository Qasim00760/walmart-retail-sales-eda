"""Clean and merge the raw Walmart files into the tables used by the notebook and the app.

Inputs (data/raw/):
    train.csv     weekly sales per store and department
    features.csv  weekly temperature, fuel price, markdowns, CPI, unemployment, holiday flag
    stores.csv    store type and size

Outputs (data/processed/):
    store_weekly_sales.csv  one row per store per week (6,435 rows)
    department_sales.csv    total sales per store and department over the whole period

Usage:
    python scripts/prepare_data.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
MARKDOWNS = [f"MarkDown{i}" for i in range(1, 6)]

# The dataset flags the week that contains each holiday. Thanksgiving and
# Christmas are flagged on the week ending the Friday after the holiday.
HOLIDAYS = {
    "2010-02-12": "Super Bowl", "2011-02-11": "Super Bowl", "2012-02-10": "Super Bowl",
    "2010-09-10": "Labor Day", "2011-09-09": "Labor Day", "2012-09-07": "Labor Day",
    "2010-11-26": "Thanksgiving", "2011-11-25": "Thanksgiving",
    "2010-12-31": "Christmas", "2011-12-30": "Christmas",
}


def load_raw():
    train = pd.read_csv(RAW / "train.csv", parse_dates=["Date"])
    features = pd.read_csv(RAW / "features.csv", parse_dates=["Date"])
    stores = pd.read_csv(RAW / "stores.csv")
    return train, features, stores


def build_store_weekly(train, features, stores) -> pd.DataFrame:
    # Department sales add up to store sales. Negative values are returns and are kept,
    # because removing them would overstate what the store actually took in.
    weekly = train.groupby(["Store", "Date"], as_index=False).agg(
        Weekly_Sales=("Weekly_Sales", "sum"), IsHoliday=("IsHoliday", "max")
    )

    feats = features.drop(columns="IsHoliday").copy()
    # A handful of markdown values are negative, which is not possible for a discount.
    for col in MARKDOWNS:
        feats.loc[feats[col] < 0, col] = 0

    df = weekly.merge(feats, on=["Store", "Date"], how="left").merge(stores, on="Store", how="left")

    # Markdown data only exists from November 2011. Before that the values are unknown,
    # not zero, so they stay empty. From that date on, an empty value means no markdown.
    tracked = df["Date"] >= "2011-11-11"
    df.loc[tracked, MARKDOWNS] = df.loc[tracked, MARKDOWNS].fillna(0)
    df["Total_MarkDown"] = df[MARKDOWNS].sum(axis=1, min_count=5)

    df["Holiday"] = df["Date"].dt.strftime("%Y-%m-%d").map(HOLIDAYS).fillna("No holiday")
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Week"] = df["Date"].dt.isocalendar().week.astype(int)

    cols = ["Store", "Type", "Size", "Date", "Year", "Month", "Week", "Weekly_Sales", "IsHoliday",
            "Holiday", "Temperature", "Fuel_Price", "CPI", "Unemployment", *MARKDOWNS, "Total_MarkDown"]
    return df[cols].sort_values(["Store", "Date"]).reset_index(drop=True)


def build_department_sales(train, stores) -> pd.DataFrame:
    dept = train.groupby(["Store", "Dept"], as_index=False).agg(
        Total_Sales=("Weekly_Sales", "sum"),
        Avg_Weekly_Sales=("Weekly_Sales", "mean"),
        Weeks=("Weekly_Sales", "size"),
        Negative_Weeks=("Weekly_Sales", lambda s: int((s < 0).sum())),
    )
    return dept.merge(stores[["Store", "Type"]], on="Store").round(2)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    train, features, stores = load_raw()
    store_weekly = build_store_weekly(train, features, stores)
    store_weekly.to_csv(OUT / "store_weekly_sales.csv", index=False)
    dept = build_department_sales(train, stores)
    dept.to_csv(OUT / "department_sales.csv", index=False)
    print(f"store_weekly_sales.csv: {len(store_weekly)} rows")
    print(f"department_sales.csv: {len(dept)} rows")
