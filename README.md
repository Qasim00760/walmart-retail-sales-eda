# Walmart Retail Sales EDA

Exploratory data analysis of weekly sales from 45 Walmart stores between February 2010 and October 2012. It measures seasonality and holiday effects, compares store types and sizes, and tests whether temperature, fuel price, CPI, unemployment or markdowns move sales.

**Live demo:** https://mq-walmart-retail-sales-eda.streamlit.app/

![Weekly sales trend](reports/figures/weekly_sales_trend.png)

## Problem

A retailer planning staff, stock and promotions needs to know which weeks will be busy and why. This project answers:

1. How do sales change through the year, and which weeks are the biggest?
2. How much do holiday weeks add?
3. How do store type and size relate to sales?
4. Do outside factors (temperature, fuel price, CPI, unemployment) or markdowns move sales?

## Dataset

Source: [Walmart Recruiting - Store Sales Forecasting](https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting) on Kaggle. The raw files are in `data/raw/`.

| File | Rows | Contents |
|---|---|---|
| train.csv | 421,570 | Weekly sales for each store and department |
| features.csv | 8,190 | Weekly temperature, fuel price, five markdown columns, CPI, unemployment and holiday flag for each store |
| stores.csv | 45 | Store type (A, B or C) and size in square feet |

`scripts/prepare_data.py` cleans and merges them into two tables in `data/processed/`:

- `store_weekly_sales.csv`: one row per store per week (6,435 rows)
- `department_sales.csv`: total sales for each store and department (3,331 rows)

## Data cleaning

- Department sales are added up to get store sales for each week.
- 1,285 department-weeks have negative sales. These are returns and are kept, because removing them would overstate what stores took in.
- Markdown data only starts on 11 November 2011. Earlier values are unknown, so they are left empty instead of being set to zero.
- 23 negative markdown values in the sales period are set to zero, since a discount cannot be negative.
- CPI and unemployment are only missing for weeks after the sales data ends, so they do not affect the analysis.
- 300 store-weeks are outliers by the 1.5 x IQR rule within each store. 254 of them are in November and December. They are real holiday-season sales, so they are kept.

## Results

**Seasonality**
- The two biggest weeks are the weeks before Christmas: $80.9M across all stores in the week ending 24 December 2010 and $77.0M in the week ending 23 December 2011.
- Sales were flat from year to year. February to October sales were $1.80B in 2010, $1.79B in 2011 and $1.83B in 2012.

**Holiday weeks** (sales compared with each store's own average week)

| Holiday week | Change |
|---|---|
| Thanksgiving | +37.6% |
| Super Bowl | +2.9% |
| Labor Day | 0.0% |
| Christmas | -7.9% |

The dataset's Christmas flag is on the week after Christmas, when sales drop. Holiday weeks overall sell more than normal weeks ($1.12M against $1.04M per store, Welch t-test p = 0.008), but almost all of the difference comes from Thanksgiving.

**Store type and size**

| Type | Stores | Avg size (sq ft) | Avg weekly sales | Share of sales | Sales per sq ft |
|---|---|---|---|---|---|
| A | 22 | 177,248 | $1.38M | 64.3% | $7.77 |
| B | 17 | 101,191 | $0.82M | 29.7% | $8.13 |
| C | 6 | 40,542 | $0.47M | 6.0% | $11.66 |

Store size has a 0.81 correlation with weekly sales. Type C stores are the smallest but use their space best.

**Other factors**

| Factor | Correlation across all store-weeks | Correlation within each store |
|---|---|---|
| Total markdown | 0.44 | 0.11 |
| Temperature | -0.06 | -0.08 |
| Fuel price | 0.01 | -0.03 |
| CPI | -0.07 | 0.00 |
| Unemployment | -0.11 | -0.02 |

Within each store, none of the economic factors has a meaningful link to sales. Markdowns look important across all stores only because large stores run large markdowns. Compared with a store's own normal level, the effect is weak (0.11).

![Holiday effect](reports/figures/holiday_effect.png)

![Store size vs sales](reports/figures/store_size_vs_sales.png)

## Web app

The Streamlit app shows the same analysis with filters for store type, individual stores and date range. Tabs:

- **Sales trend:** weekly sales with holiday weeks marked, and a monthly heatmap
- **Holidays:** holiday effect chart, table and t-test
- **Stores:** store type summary, size vs sales, sales by type and store ranking
- **Sales drivers:** correlation of sales with size, markdowns and economic factors
- **Departments:** top departments and full department table
- **Data quality:** cleaning notes, missing values, outliers and a download of the filtered data

## Tech stack

Python, Pandas, NumPy, Matplotlib, Seaborn, SciPy, Streamlit, Jupyter Notebook

## Project structure

```
walmart-retail-sales-eda/
├── app.py                              Streamlit app
├── data/
│   ├── raw/                            Original Kaggle files
│   └── processed/                      Cleaned tables used by the notebook and the app
├── notebooks/
│   └── walmart_retail_eda.ipynb        Full analysis with charts and findings
├── reports/
│   ├── figures/                        Charts exported by the notebook
│   ├── store_ranking.csv
│   ├── department_summary.csv
│   └── driver_correlations.csv
├── scripts/
│   └── prepare_data.py                 Cleans and merges the raw files
├── src/
│   └── analysis.py                     Analysis and chart functions used by the notebook and the app
├── requirements.txt
└── README.md
```

## Run locally

```bash
git clone https://github.com/Qasim00760/walmart-retail-sales-eda.git
cd walmart-retail-sales-eda
pip install -r requirements.txt
streamlit run app.py
```

To rebuild the processed data from the raw files:

```bash
python scripts/prepare_data.py
```

To run the notebook:

```bash
pip install notebook
jupyter notebook notebooks/walmart_retail_eda.ipynb
```

## Author

Muhammad Qasim
[Portfolio](https://qasim.devsil.com) | [LinkedIn](https://www.linkedin.com/in/muhammad-qasim-1944b8349) | [GitHub](https://github.com/Qasim00760)
