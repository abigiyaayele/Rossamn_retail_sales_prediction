"""Charts saved into images/ for the README and the app."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b5b5b5"
INK, MUTED = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#dddddd",
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 14,
})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def _bars(names, values, labels, title, xlabel, path, colors):
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(names) + 1.6))
    ax.barh(names, values, color=colors, height=0.62)
    for i, (value, label) in enumerate(zip(values, labels)):
        ax.text(value + max(values) * 0.012, i, label, va="center", color=INK)
    ax.invert_yaxis()
    ax.set(title=title, xlabel=xlabel, xlim=(0, max(values) * 1.15))
    ax.tick_params(length=0)
    _save(fig, path)


def plot_model_comparison(test_scores, path):
    names = list(test_scores)
    values = [test_scores[n]["MAE"] for n in names]
    _bars(names, values, [f"€{v:,.0f}" for v in values], "Average error on six unseen weeks",
          "Average error per store per day (lower is better)", path,
          [GREY if n == "Baseline" else BLUE for n in names])


def plot_importance(names, values, path, top=10):
    ranked = sorted(zip(names, values), key=lambda p: -p[1])[:top]
    names, values = zip(*ranked)
    _bars(names, values, [f"{v:.3f}" for v in values], "What the forecast depends on most",
          "Average SHAP value, ignoring the sign (0.1 moves a forecast by about 10%)", path, BLUE)


def plot_actual_vs_predicted(dates, actual, predicted, path):
    daily = pd.DataFrame({"Date": dates, "actual": actual, "predicted": predicted}).groupby("Date").sum() / 1e6
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(daily.index, daily["actual"], color=BLUE, lw=2, label="Actual")
    ax.plot(daily.index, daily["predicted"], color=ORANGE, lw=2, label="Predicted")
    ax.set(title="Total sales of all stores over the six test weeks", ylabel="€ million per day", ylim=0)
    ax.set_xlabel("Weeks start on Monday, 2015. Most stores close on Sunday.")
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncols=2, loc="upper right", bbox_to_anchor=(1, 1.13))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    _save(fig, path)
