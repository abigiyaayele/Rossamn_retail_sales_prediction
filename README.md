# Rossmann sales forecast

Predicts daily sales for each of 1,115 Rossmann drugstores, up to six weeks ahead, so a finance team can plan stock, staff and promotions.

**Result:** on six weeks the model had never seen, its average error is **€625 per store per day (9% of sales)**. That is 16% lower than a simple baseline.

![The app](images/app.png)

## Results

Tested on 20 June to 31 July 2015, open days only.

| Model | Average error (MAE) | Error as share of sales | RMSPE | R² |
|---|---|---|---|---|
| Baseline: store's average for that weekday, with or without promo | €744 | 10.7% | 0.147 | 0.868 |
| Random forest | €689 | 9.9% | 0.145 | 0.891 |
| **Gradient boosting** | **€625** | **9.0%** | **0.129** | **0.910** |

![Actual and predicted sales](images/actual_vs_predicted.png)

The app also gives a range for each forecast. It is meant to hold 80% of days, and it held 82% in the test weeks.

### Why the data is split by date

A forecast is always about the future, so the model must be tested on dates after its training dates.

| Same model, different test | Average error |
|---|---|
| Random split | €486 |
| Split by date | €625 |

The random split looks better only because the model has already seen the days just before and after each test day. The first version of this project made that mistake.

### LSTM

A small LSTM predicts the next day's average sales per store from the previous 48 days, closed stores included.

| Model | Average error (MAE) | R² |
|---|---|---|
| LSTM | €599 | 0.915 |
| Baseline: same day two weeks earlier | €392 | 0.950 |

The LSTM **loses** to the baseline. It has only 942 days to learn from, and it does not know which days have promos. These errors can't be compared with the table above, because this is a different and easier task.

## What drives the forecast

![Feature importance](images/feature_importance.png)

The store's own past sales for that weekday and promo setting matter most by far. The other features make small corrections. `Customers` is never used, because future customer numbers are unknown.

## How it works

1. **Clean:** keep the days when stores were open. Closed days always have zero sales and would make the scores look too good.
2. **Split by date:** train until 8 May 2015, choose the model on the next six weeks, then test on the last six weeks.
3. **Features:** calendar, promotions, holidays, store type, competition, and the store's past average sales, learned from training dates only.
4. **Train** on log(sales), so a 10% miss counts the same in a small store and a large one.
5. **Final model:** trained again on all the data, for the app.

## Run it

You need Python 3.13.

```sh
git clone https://github.com/abigiyaayele/rossamn_retail_sales_prediction.git
cd rossamn_retail_sales_prediction
pip install -r requirements.txt
streamlit run app.py
```

The app uses the saved model, so it does not need the data. To train again, put `train.csv` and `store.csv` from [Kaggle](https://www.kaggle.com/c/rossmann-store-sales/data) in `data/`, then run:

```sh
python -m forecast.train   # about 2 minutes on 4 CPU cores, no GPU
python -m forecast.lstm    # under a minute
python -m pytest
```

## Project structure

```
app.py               Streamlit app
forecast/
  features.py        cleaning, date split and features
  train.py           compares the models and saves the best one
  lstm.py            LSTM and its baseline
  metrics.py         the scores
  plots.py           the charts
tests/               automatic tests, run on every pull request
model/               saved model used by the app
reports/             measured scores (JSON)
dashboard/           page with the exploration charts
Notebook/            data exploration, and the first version of the models
Scripts/             helper code from the first version
```

## Limits and next steps

- The data ends in July 2015, so the app forecasts August and September 2015.
- The model does not follow recent growth in a store closely. A next step is to add each store's sales from recent weeks, always at least six weeks old.
- The test covers one summer period. Testing on several periods, including Christmas, would show how stable the error is.

## Author

Abigiya Ayele
