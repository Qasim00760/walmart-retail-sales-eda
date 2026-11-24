"""Streamlit app for exploring Walmart weekly store sales.

Run locally:
    streamlit run app.py
"""

import streamlit as st

from src.analysis import (
    department_summary,
    driver_correlations,
    flag_outliers,
    holiday_effect,
    holiday_ttest,
    load_departments,
    load_store_weekly,
    missing_report,
    plot_driver_correlations,
    plot_holiday_effect,
    plot_monthly_heatmap,
    plot_sales_by_type,
    plot_sales_over_time,
    plot_size_vs_sales,
    plot_top_departments,
    store_ranking,
    store_type_summary,
)

st.set_page_config(page_title="Walmart Retail Sales EDA", layout="wide")


@st.cache_data
def get_data():
    return load_store_weekly(), load_departments()


all_weeks, all_depts = get_data()

st.title("Walmart Retail Sales EDA")
st.write(
    "Exploratory analysis of weekly sales from 45 Walmart stores (February 2010 to October 2012): "
    "seasonality, holiday weeks, store type and size, and whether temperature, fuel price, CPI, "
    "unemployment or markdowns move sales."
)

# ---------------------------------------------------------------- filters
with st.sidebar:
    st.header("Filters")
    types = st.multiselect("Store type", ["A", "B", "C"], default=["A", "B", "C"])
    store_options = sorted(all_weeks.loc[all_weeks["Type"].isin(types), "Store"].unique())
    stores = st.multiselect("Stores (leave empty for all)", store_options)
    start, end = all_weeks["Date"].min().date(), all_weeks["Date"].max().date()
    date_range = st.slider("Date range", min_value=start, max_value=end, value=(start, end), format="MMM YYYY")
    st.caption("Source: Walmart Recruiting Store Sales Forecasting dataset (Kaggle).")

df = all_weeks[all_weeks["Type"].isin(types)]
if stores:
    df = df[df["Store"].isin(stores)]
df = df[(df["Date"].dt.date >= date_range[0]) & (df["Date"].dt.date <= date_range[1])]
dept = all_depts[all_depts["Store"].isin(df["Store"].unique())]

if df.empty:
    st.warning("No data for the selected filters.")
    st.stop()

# ---------------------------------------------------------------- headline numbers
weekly_total = df.groupby("Date")["Weekly_Sales"].sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Stores", df["Store"].nunique())
c2.metric("Total sales", f"${df['Weekly_Sales'].sum() / 1e9:,.2f}B")
c3.metric("Average week (selected stores)", f"${weekly_total.mean() / 1e6:,.1f}M")
c4.metric("Best week", weekly_total.idxmax().strftime("%d %b %Y"), f"${weekly_total.max() / 1e6:,.1f}M", delta_color="off")

tab_trend, tab_holidays, tab_stores, tab_drivers, tab_depts, tab_quality = st.tabs(
    ["Sales trend", "Holidays", "Stores", "Sales drivers", "Departments", "Data quality"]
)

with tab_trend:
    st.pyplot(plot_sales_over_time(df))
    if df["Year"].nunique() > 1 or df["Month"].nunique() > 1:
        st.pyplot(plot_monthly_heatmap(df))
    st.caption(
        "The two highest weeks are the weeks before Christmas, which the dataset does not flag "
        "as holiday weeks. Thanksgiving week is the next highest."
    )

with tab_holidays:
    left, right = st.columns([3, 2])
    if df["IsHoliday"].any():
        left.pyplot(plot_holiday_effect(df))
    else:
        left.info("The selected date range has no holiday weeks.")
    right.dataframe(holiday_effect(df), hide_index=True, width="stretch")
    if df["IsHoliday"].any() and (~df["IsHoliday"]).any():
        t = holiday_ttest(df)
        right.markdown(
            f"**Welch t-test, holiday vs normal weeks:** holiday weeks average "
            f"${t['holiday_mean'] / 1e6:.2f}M per store against ${t['non_holiday_mean'] / 1e6:.2f}M, "
            f"t = {t['t_statistic']:.2f}, p = {t['p_value']:.4f}."
        )
    st.caption(
        "The dataset's Christmas flag falls on the week after Christmas, when sales drop. "
        "Sales are compared with each store's own average week so that large and small stores count equally."
    )

with tab_stores:
    st.dataframe(store_type_summary(df), hide_index=True, width="stretch")
    left, right = st.columns(2)
    left.pyplot(plot_size_vs_sales(df))
    right.pyplot(plot_sales_by_type(df))
    st.subheader("Store ranking")
    st.dataframe(store_ranking(df), hide_index=True, width="stretch")

with tab_drivers:
    left, right = st.columns([2, 3])
    left.pyplot(plot_driver_correlations(df))
    right.dataframe(driver_correlations(df), hide_index=True, width="stretch")
    right.markdown(
        "**Across all store-weeks** mixes big and small stores, so anything that grows with store size "
        "looks related to sales. **Within each store** compares a store only with itself. Markdowns look "
        "strong in the first column only because larger stores run larger markdowns."
    )

with tab_depts:
    left, right = st.columns([3, 2])
    left.pyplot(plot_top_departments(dept))
    right.dataframe(department_summary(dept), hide_index=True, width="stretch", height=420)
    st.caption("Department numbers are anonymized in the source data. Negative weeks are weeks where returns exceeded sales.")

with tab_quality:
    st.markdown(
        "- Store sales are the sum of all department sales for that store and week.\n"
        "- Markdown data only starts on 11 Nov 2011. Earlier values are unknown and left empty, not set to zero.\n"
        "- 23 negative markdown values in the analysis period were set to zero.\n"
        "- 1,285 department-weeks have negative sales (returns). They are kept in store totals."
    )
    st.dataframe(missing_report(df), width="stretch")
    outliers = flag_outliers(df)
    st.markdown(
        f"**Outliers (1.5 x IQR within each store):** {int(outliers.sum())} store-weeks, of which "
        f"{int(df.loc[outliers, 'Month'].isin([11, 12]).sum())} are in November or December. "
        "They are real holiday-season sales, so they are kept."
    )
    st.dataframe(df.drop(columns=["Sales_Index"]), hide_index=True, width="stretch")
    st.download_button("Download filtered data", df.to_csv(index=False), file_name="walmart_store_weekly.csv")
