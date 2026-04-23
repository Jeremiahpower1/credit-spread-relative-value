# US vs Euro High Yield Option-Adjusted Spread: Relative Value Analysis.

This project evaluates the relative value of Euro High Yield (HY) credit spreads against US HY using OLS regression, identifying whether Euro HY is trading rich or cheap relative to its US-implied fair value.


## Overview

- US and Euro HY spreads move together but are not directly comparable due to differences in index composition.
- US HY carries more CCC and energy exposure while Euro HY is more BB-heavy and financials-skewed.
- A simple spread differential is not particularly meaningful, so OLS regression is used to control for the structural difference and derive a cleaner relative value signal.
- The output is a daily residual series and empirical CDF that can be used to assess whether Euro HY is trading rich or cheap relative to its US-implied fair value.

## Results

![Residual Distribution](assets/residual_distribution.png)

- At the time of analysis, Euro HY was trading marginally rich to its US-implied fair value at -5.3 bps.
- This sits at the 42nd percentile of the historical residual distribution, suggesting no strong relative value signal at present.
- Both markets are trading well inside their sample means, consistent with the broader spread compression seen across global credit over the period.

## Methodology

- OLS regression of Euro HY OAS on US HY OAS to derive a US-implied fair value for Euro HY.
- Residuals are calculated as the deviation of observed Euro HY from the model-implied level.
- Positive residuals indicate Euro HY is trading cheap to fair value, negative values rich.
- An empirical CDF is used over a histogram as it gives a direct percentile read on the current residual.

## Data

- Daily Option-Adjusted Spread data sourced from FRED.
- [ICE BofA US High Yield Index OAS](https://fred.stlouisfed.org/series/BAMLH0A0HYM2)
- [ICE BofA Euro High Yield Index OAS](https://fred.stlouisfed.org/series/BAMLHE00EHYIOAS)
- Sample period: April 2023 to April 2026.

## Project Structure

```
├── assets/
│   ├── spread_series.png
│   ├── scatter.png
│   ├── residual_series.png
│   └── residual_distribution.png
├── data/
│   ├── raw/              # Raw CSV files downloaded from FRED
│   └── processed/        # Merged daily series
├── notebooks/
│   └── project.ipynb     # Main analysis notebook
└── scripts/
├── data_cleaning.py  # Merges raw data into a single daily series
├── analysis.py       # Regression, residuals and summary statistics
└── charts.py         # Visualisation functions
```


## Tools

- `pandas` and `numpy` for data manipulation.
- `scipy` for OLS regression.
- `matplotlib` and `seaborn` for visualisation.

## Usage

- Run `data_cleaning.py` to merge the raw FRED data into a single daily series.
- Open `notebooks/project.ipynb` and run all cells.

Requires Python 3.14+. Install dependencies with:

```
pip install -r requirements.txt
```

