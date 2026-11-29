# Walmart Retail Sales EDA

Exploratory analysis of weekly sales from 45 Walmart stores between February 2010 and October 2012. It shows seasonality and holiday effects, compares store types and sizes, and tests whether temperature, fuel price, CPI, unemployment or markdowns move sales, for retail analysts planning stock and staff.

## Live Demo

https://mq-walmart-retail-sales-eda.streamlit.app/

## Tech Stack

Python, Pandas, NumPy, SciPy, Matplotlib, Seaborn, Streamlit, Jupyter Notebook

## Getting Started

```bash
git clone https://github.com/Qasim00760/walmart-retail-sales-eda.git
cd walmart-retail-sales-eda
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. It reads the cleaned tables in `data/processed/`, which `python scripts/prepare_data.py` rebuilds from the original Kaggle files in `data/raw/`.

The full analysis is in `notebooks/walmart_retail_eda.ipynb`.

Data source: [Walmart Recruiting, Store Sales Forecasting](https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting) on Kaggle.

## Environment Variables

None. The project does not use API keys or secrets. `.env.example` is included and explains this.

## Screenshots

![Streamlit app showing weekly sales across all stores with holiday weeks marked](docs/screenshots/app.png)

## Project Structure

```
app.py          Streamlit app
src/            analysis and chart functions shared by the app and the notebook
notebooks/      full analysis with findings
data/raw/       original Kaggle files
data/processed/ cleaned tables used by the app
scripts/        cleaning and merging script
reports/        exported tables and charts
```
