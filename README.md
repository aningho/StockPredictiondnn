# Next-Day Stock Movement Prediction with a Maxout DNN

Can the intraday price path of a US stock today help predict whether it gains **1% or more** in the next session? This project downloads 10-minute bars, trains a small neural network, and backtests a daily Top-K strategy.

> Research and learning project. Not financial advice.

## Pipeline

1. **Download**: 10-minute bars from Alpaca (IEX feed, adjusted prices).
2. **Features**: 26 cumulative returns from the first bar of each day, plus the stock identity.
3. **Label**: `1` if the next trading day's window return (first open to last close) is at least 1%, else `0`.
4. **Model**: Maxout network that outputs the probability of class `1`.
5. **Backtest**: each day, pick the 5 or 10 highest-probability stocks, buy them equally weighted at the next window's open and sell at its close.

**Time window:** only bars from 19:30 to 23:59 IST are used. This is **not the full US session**. It is about 10:00–14:30 New York time during US daylight saving, and 09:00–13:30 (including 30 minutes of pre-market) otherwise.

## Data

| Split | Period | Samples |
|---|---|---|
| Training | 2020–2022 (first rows: July 2020) | 28,296 |
| Validation | Last 10% of the training period | 3,144 |
| Test | 2023 | 13,022 |

The list has 55 US-listed tickers, mostly large-cap and technology. 53 have training data.

## Model

| Setting | Value |
|---|---|
| Inputs | 26 returns + 5-dimensional stock embedding |
| Layers | 31 → 31 → 10 → 5 → 2 (Maxout, softmax output) |
| Dropout | 0.1 on returns, 0.5 on the first two hidden layers |
| Regularization | L1 = 0.00001 |
| Training | Adam (0.001), batch 256, class weights, early stopping (patience 30) |

## Results (test year 2023)

### Classification

| Metric | Value |
|---|---|
| ROC-AUC | 0.626 |
| Precision | 0.259 |
| Recall | 0.614 |
| F1 | 0.365 |
| Accuracy | 0.585 |

About 19% of test samples are positive. A precision of 26% is therefore about 1.3 times better than random picking. Accuracy is not very informative here: always predicting `0` would score about 81%.

### Backtest, before transaction costs (249 days)

| Metric | Top-5 | Top-10 |
|---|---|---|
| Cumulative return | 44.85% | 38.91% |
| Annualized return | 45.50% | 39.46% |
| Sharpe ratio (risk-free = 0) | 1.86 | 1.82 |
| Maximum drawdown | -15.27% | -12.80% |
| Daily volatility | 1.35% | 1.22% |
| Win rate (days) | 56.63% | 55.02% |

**Costs matter a lot.** The strategy buys and sells every day. At an assumed 0.1% per round trip, the estimated cumulative return falls to roughly 13% (Top-5) and 8% (Top-10).

## Limitations

- No benchmark yet, so it is unclear how much of the return comes from the model and how much from a strong 2023.
- The stock list was chosen with hindsight, which likely flatters the results.
- One test year and one random seed.
- Missing IEX bars can shift features, because bars are matched by position rather than clock time.
- Slippage and market impact are not modelled.

## Setup

```bash
pip install pandas numpy tensorflow scikit-learn alpaca-py tzdata

export APCA_API_KEY_ID="your_key"
export APCA_API_SECRET_KEY="your_secret"

python download_data.py   # training.csv, testing.csv
python preprocess.py      # training_final.csv (repeat for testing_final.csv)
python train_dnn.py       # dnn_predictions.csv
python backtest.py        # metrics and daily performance files
```

## Future work

- Compare against an equal-weight portfolio of all the stocks over the same window.
- Use the regular US session in New York time.
- Walk-forward testing over several years and seeds.
- Compare with logistic regression, random forest and gradient boosting.
- Add volume, volatility and market-index features.
