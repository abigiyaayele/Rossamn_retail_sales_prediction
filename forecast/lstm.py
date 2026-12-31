"""LSTM that predicts tomorrow's average sales per store from the previous 48 days.

It keeps the network of Notebook/DeepLearning.ipynb (LSTM 8 -> LSTM 4 -> 1) and fixes its evaluation:
  * the notebook compared scaled predictions (-1 to 1) with real sales, so its error was meaningless
  * the scaler is now fitted on the training days only
  * the result is compared with a simple baseline

Run from the repository root:  python -m forecast.lstm
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from forecast.metrics import scores

WINDOW, TEST_DAYS, EPOCHS = 48, 42, 150


class SalesLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.LSTM(1, 8, batch_first=True)
        self.second = nn.LSTM(8, 4, batch_first=True)
        self.out = nn.Linear(4, 1)

    def forward(self, x):
        x, _ = self.first(x)
        x, _ = self.second(x)
        return self.out(x[:, -1])


def make_windows(series, window=WINDOW):
    """Each input is `window` days in a row, and its target is the day right after."""
    x = np.stack([series[i:i + window] for i in range(len(series) - window)])
    return x[:, :, None].astype("float32"), series[window:, None].astype("float32")


def main(data_folder):
    torch.manual_seed(42)
    df = pd.read_csv(f"{data_folder}/train.csv", usecols=["Date", "Sales"], parse_dates=["Date"])
    sales = df.groupby("Date")["Sales"].mean().sort_index().to_numpy(float)

    train_part = sales[:-TEST_DAYS]
    low, high = train_part.min(), train_part.max()
    scaled = 2 * (sales - low) / (high - low) - 1
    x, y = make_windows(scaled)
    x_train, y_train = map(torch.from_numpy, (x[:-TEST_DAYS], y[:-TEST_DAYS]))

    model = SalesLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    loss_fn = nn.HuberLoss()
    for epoch in range(EPOCHS):
        for batch in torch.randperm(len(x_train)).split(32):
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        scaled_pred = model(torch.from_numpy(x[-TEST_DAYS:])).numpy().ravel()
    predicted = (scaled_pred + 1) / 2 * (high - low) + low  # back to euros before scoring

    actual = sales[-TEST_DAYS:]
    results = {}
    for name, pred in {
        "LSTM": predicted,
        "Baseline: same day two weeks earlier": sales[-TEST_DAYS - 14:-14],
    }.items():
        # R2 and MAE only: Sundays are near zero, so percentage errors would mislead
        full = scores(actual, pred)
        results[name] = {"MAE": full["MAE"], "R2": full["R2"]}
    with open("reports/lstm_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data", help="folder with train.csv")
    main(parser.parse_args().data)
