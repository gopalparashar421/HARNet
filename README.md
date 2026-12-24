# Description

PyTorch implementation of the HARNet model for realized volatility forecasting.

# Publication

R. Reisenhofer, X. Bayer, and N. Hautsch <br />
HARNet: A Convolutional Neural Network for Realized Volatility Forecasting <br />
arXiv preprint arXiv:2205.07719, 2022 <br />
[https://doi.org/10.48550/arXiv.2205.07719](https://doi.org/10.48550/arXiv.2205.07719)

Please cite the paper above when using the HARNet package in your research.

# Architecture

The default preset architecture is the HARNet for aggregation lags
`[1, 5, 20]`. It is a hierarchy of left-causal dilated convolutions: the
5-day feature is computed from the daily input, and the 20-day feature is
computed from that 5-day feature. This matches the recursive topology
described in Section 4.1 of the paper.

```mermaid
flowchart LR
    One["1<br/>constant feature"] --> Cat
    RV["RV input<br/>[B, T, 1]<br/>1-day RV"] --> Identity["Identity<br/>1-day feature"]
    RV --> C5["Causal Conv1d<br/>kernel 5, dilation 1<br/>1/5 initialized weights"]
    C5 --> A5["Activation<br/>configurable"]
    A5 --> C20["Causal Conv1d<br/>kernel 4, dilation 5<br/>1/4 initialized weights"]
    C20 --> A20["Activation<br/>configurable"]
    Identity --> Cat["Concatenate features"]
    A5 --> Cat
    A20 --> Cat
    Cat --> Linear["Bias-free linear output"]
    Linear --> Clip["Clamp to configured lower bound<br/>and 1000"]
    Clip --> Forecast["One-day-ahead<br/>RV forecast"]
```

For the default Receptive-Field-20 presets, the feature vector is
`[1, RV, RV(5), RV(20)]`. The output weights are initialized from a fitted
HAR baseline (OLS, WLS, or log-OLS) and then trained with the selected loss.
The configurable activation is ReLU by default. The HARNet-80 presets extend
the hierarchy with nested lags `[1, 5, 20, 40, 80]`.

`HARNetSVJ` uses the same hierarchy for the realized variance and realized
semivariance channels, with signed jumps bypassed to the final linear layer.
Its default preset therefore accepts `[RV, RSV, signed jumps]` and initializes
the two average channels from the fitted HAR-SVJ baseline.

# Installation

This project uses [uv](https://docs.astral.sh/uv/) for environment and dependency management (requires Python 3.11+).

Clone the repository and sync dependencies:

```bash
cd HARNet
uv sync
```

This creates a `.venv` virtual environment, installs all locked dependencies from `uv.lock`, and installs the `harnet` package in editable mode.

If you prefer not to use `uv`, you can still install the package with pip:

```bash
pip install -e .
```

# Usage

From the `HARNet` root directory, run single experiments based on one of the preset configuration files:

```bash
uv run harnet ./configs/RV/RecField_20/HAR20_OLS.in
uv run harnet ./configs/RV/RecField_20/QLIKE/HARNet20_QLIKE_OLS.in
```

Start experiments for all preset configuration files:

```bash
uv run /bin/bash run_all.sh
```

You can also activate `.venv` (`source .venv/bin/activate`) and run `harnet` directly.

Results and TensorBoard logs for all experiments are saved in `./results` and `./tb` (or the paths configured in your `.in` file).

# Using Yahoo Finance data

The default examples use `data/MAN_data.csv`, sourced from the Oxford-Man Institute. The CLI currently reads that CSV format; it does not download prices itself. You can use [yfinance](https://pypi.org/project/yfinance/) to build a compatible CSV from other Yahoo Finance tickers. Install it separately (`uv pip install yfinance`) if you want to try this optional example.

This example uses squared daily log returns as a simple variance proxy. It is not equivalent to Oxford-Man realized variance, which is estimated from intraday data. The example creates the `Date`, `Symbol`, and `rv5_ss` columns expected by the existing loader:

```python
import numpy as np
import pandas as pd
import yfinance as yf

tickers = ["BTC-USD", "ETH-USD", "GC=F"]
rows = []
for ticker in tickers:
    prices = yf.Ticker(ticker).history(
        start="2018-01-01", end="2025-01-01", auto_adjust=True
    )["Close"].dropna()
    if prices.empty:
        raise ValueError(f"No Yahoo Finance price data returned for {ticker}")
    daily_variance_proxy = np.log(prices / prices.shift(1)).pow(2).dropna()
    rows.append(pd.DataFrame({
        "Date": daily_variance_proxy.index,
        "Symbol": ticker,
        "rv5_ss": daily_variance_proxy.values,
    }))

pd.concat(rows, ignore_index=True).to_csv("data/yfinance_rv.csv", index=False)
```

Yahoo Finance tickers such as `BTC-USD` and `ETH-USD` are examples for crypto; `GC=F` (gold) and `CL=F` (crude oil) are examples for futures. Yahoo's `=F` symbols generally represent continuous/front-month series, not a specific expiry contract, and symbols or historical coverage can change. Check that the selected ticker returns enough data for your train/test years.

To run an experiment, use a copy of a preset `.in` JSON config and change `path_MAN` to `./data/yfinance_rv.csv`, `asset` to one of the symbols above, and the train/test year settings to years present in the downloaded data. For example, set `asset` to `BTC-USD`; run another experiment with a different config for each ticker. `HARNetSVJ` needs realized semivariance and signed-jump inputs, which this daily-price example does not produce.

# About

The HARNet package was developed by Rafael Reisenhofer and Xandro Bayer.

The data in [data/MAN_data.csv](data/MAN_data.csv) was obtained from the [Oxford-Man Institute website](https://realized.oxford-man.ox.ac.uk).

If you have any questions, please contact [rafael.reisenhofer@uni-bremen.de](mailto:rafael.reisenhofer@uni-bremen.de).
