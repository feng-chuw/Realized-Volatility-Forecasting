# Forecasting 24-hour realized volatility for BTC and ETH

How much does a model that includes order book and trading activity data improve on a simple historical volatility forecast? This project compares a pooled LightGBM model with two historical benchmarks for BTC/USDT and ETH/USDT. Every hour, it forecasts annualized realized volatility over the next 24 hours.

The study covers **61,394 hourly asset observations** from June 2019 through December 1, 2022. The model uses **45 inputs**, including an asset identifier, and updates monthly.

## Results

In the saved forecasts, the gap between LightGBM and a simple average of daily, weekly and monthly volatility was larger for ETH than for BTC. The table compares the same **13,057 timestamps per asset** from June 4, 2021 through November 30, 2022 at 00:00.

| Forecast | BTC IC ↑ | BTC RMSE ↓ | ETH IC ↑ | ETH RMSE ↓ |
| --- | ---: | ---: | ---: | ---: |
| Trailing 24-hour RV | 0.486 | 0.295 | 0.559 | 0.349 |
| Equal-weight mean of 1-, 7- and 30-day RV | 0.492 | 0.258 | 0.540 | 0.319 |
| Weighted LightGBM | **0.523** | **0.252** | **0.619** | **0.297** |

IC is the Pearson correlation between forecasts and outcomes over time for each asset. RMSE uses decimal annualized volatility units. An RMSE of 0.25 corresponds to 25 volatility percentage points.

> **Evaluation caveat**  
> The main script prints a full-sample mean IC of **0.777** on the reference predictions. The first model also predicts earlier observations, including its training data. Removing that backfill gives a rolling-period mean IC of **0.571**. Two features still use full-sample ranks, so future observations affect earlier features. Treat these numbers as exploratory estimates. A clean out-of-sample test requires past-only ranks, fresh model fits and a separate evaluation period.

Adjacent hourly targets share 23 of 24 returns. The observation count therefore overstates the number of independent forecasts. An ablation using the same model with only historical RV inputs would help isolate the contribution of market microstructure.

## Model and data

The pipeline computes features separately for each asset, then pools the rows for training. LightGBM treats `base` as a categorical input. Each prediction uses the asset's own market observations.

| Feature group | Examples |
| --- | --- |
| Volatility | Hourly log return and trailing RV over 24, 168 and 720 hours |
| Order book | Bid share of quoted depth, depth imbalance and relative spread |
| Price and trading activity | Normalized prices, volume, trade value, trade counts and quote counts |
| Calendar | Day of week and fraction of the day elapsed |

For a complete window of hourly close prices, the label at time $t$ is

$$
r_t = \log(P_t / P_{t-1}), \qquad
\mathrm{RV}_{t,t+24} = \sqrt{365\sum_{i=1}^{24} r_{t+i}^2}.
$$

The implementation accepts at least 19 valid hourly returns per 24-hour window. It annualizes their mean squared return by multiplying by $365 \times 24$ before taking the square root.

Training uses 500 boosting rounds, maximum tree depth 5 and learning rate 0.05. Each observation receives weight $1/(y^2 + 0.001)$, where $y$ is the realized volatility label. This gives lower-volatility observations more influence.

### Monthly training schedule

| Stage | Rule for cutoff T | First cycle |
| --- | --- | --- |
| Fit | T minus 720 days, exclusive, through T minus 24 hours, inclusive | June 12, 2019 at 01:00 through May 31, 2021 at 00:00 |
| Label availability | The last training label ends at T | June 1, 2021 at 00:00 |
| Forecast | Begin three days after T and stop before the next cycle starts | June 4, 2021 at 00:00 through July 3, 2021 at 23:00 |

The one-day label allowance leaves 719 days of training observations per complete window. The implementation skips non-finite training labels.

## Run locally

Use the repository root as the working directory. The reference environment used Python 3.9.13. The dependency file lists the versions used to check the main pipeline.

```sh
python -m pip install -r requirements.txt
python -c "from pathlib import Path; Path('data').mkdir(exist_ok=True); Path('Cache').mkdir(exist_ok=True)"
```

### Check the label calculation without market data

With a constant hourly log return of 0.001, the first 24-hour label should equal $0.001 \sqrt{8760}$. Run this in Python after installing the dependencies.

```python
import numpy as np
import pandas as pd
from rv_forecasting.featrues import Features

prices = pd.DataFrame({"close": 100 * np.exp(0.001 * np.arange(25))})
target = Features.rv_24(prices, window=24, scale_window=365 * 24)
np.testing.assert_allclose(target[0], 0.001 * np.sqrt(8760))
assert np.isnan(target[1:]).all()
```

### Supply hourly market data

The original Parquet file, model caches and prediction CSV are excluded from the public upload. To run the full experiment, place a compatible dataset at the following path.

```text
data/DC_Features_20190401_20221224.parquet
```

Use one row per hour and asset, with a parseable `date` and lowercase `base` values of `btc` and `eth`. Use a single quote currency (USDT in the reference sample). The input must include these 19 numeric fields in addition to the two keys.

```text
open high low close vwap twap awap
volume tradeval ntrade ntrade_up ntrade_down ntrade_flat
close_ask close_bid close_asksize close_bidsize close_spread nquote
```

The default date filter runs from 2019-06-01 00:00 through 2022-12-01 00:00 inclusive. For a different sample, adjust the dates in [rv_signal.py](rv_signal.py). Allow enough history for the initial 720-day lookback, the next monthly cutoff and the three-day delay.

```sh
python rv_signal.py
```

The script writes hourly forecasts to `rv_forecasting_result.csv` and mean feature gain to `Cache/features_importance.jpg`. It reuses models in `ModelCache/RV_24h_Models/` by cutoff date. Use an empty model cache when changing data, features or hyperparameters.

<details>
<summary>Recompute the rolling-period table from a local prediction CSV</summary>

Run the following Python snippet from the repository root. It evaluates the reference date range and uses the same timestamps for all three forecasts within each asset.

```python
import numpy as np
import pandas as pd
from rv_signal import ROOT_DIR
from rv_forecasting.featrues import Features

pred = pd.read_csv("rv_forecasting_result.csv", index_col="date", parse_dates=True)
raw = pd.read_parquet(ROOT_DIR, columns=["date", "base", "close"])
raw["date"] = pd.to_datetime(raw["date"])
for symbol in ("BTC", "ETH"):
    bars = raw[raw.base == symbol.lower()].set_index("date").sort_index()
    bars = bars.loc["2019-06-01 00:00":"2022-12-01 00:00"]
    rv = pd.DataFrame({h: Features.rv(bars, h, 8760) for h in (24, 168, 720)}, index=bars.index)
    scores = pd.DataFrame({
        "target": rv[24].shift(-24),
        "trailing": rv[24],
        "average": rv.mean(axis=1, skipna=False),
        "model": pred[symbol],
    }).loc["2021-06-04":].dropna()
    y = scores.pop("target")
    print(symbol, len(y))
    print(pd.DataFrame({
        "IC": scores.corrwith(y),
        "RMSE": np.sqrt(scores.sub(y, axis=0).pow(2).mean()),
    }).round(3))
```

</details>

## Source guide

| File | Purpose |
| --- | --- |
| [rv_signal.py](rv_signal.py) | Configure the experiment, roll the training window and export predictions |
| [data_module.py](rv_forecasting/data_module.py) | Read, align and combine the two asset series |
| [featrues.py](rv_forecasting/featrues.py) | Calculate features and future RV labels |
| [gbdt_module.py](rv_forecasting/gbdt_module.py) | Train, cache and score LightGBM models |
| [utils.py](rv_forecasting/utils.py) | Load data, calculate IC and plot feature importance |
| [optim_params.py](optim_params.py) | Optional Optuna experiment using a separate local path and a random split |

The main pipeline uses fixed parameters. The optional search needs Optuna and a local update to `ROOT_DIR`. Its random split can put overlapping labels into training and validation. Use chronological splits with a 24-hour gap before using tuning results to select a forecasting model.
