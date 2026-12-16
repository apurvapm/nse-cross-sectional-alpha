"""
validation.py — how we split time into "train" and "test" without cheating.

Every model in this project (Ridge, LightGBM, hybrid ...) is evaluated through
`walk_forward()` below, so all models are judged on exactly the same folds.

Three ideas, all about not letting the future leak into the past
----------------------------------------------------------------
1. Walk-forward: train only on years BEFORE the test year, then move forward.
       fold 2016: train 2011-2015  -> test 2016
       fold 2017: train 2012-2016  -> test 2017
       ...
       fold 2023: train 2018-2022  -> test 2023
2. Purge + embargo: drop the last HORIZON + EMBARGO_DAYS trading days before
   each test year from training (see config.py for why).
3. The vault: dates from config.VAULT_START onward are never used, neither as
   training data nor as test data, until the final run in Part 3.
   `dev_data()` removes them, and walk_forward() refuses to test in the vault
   unless you explicitly pass open_vault=True.
"""

from typing import Callable

import numpy as np
import pandas as pd

import config

VAULT_START = pd.Timestamp(config.VAULT_START)


def dev_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    The development data set: everything we are allowed to look at in Parts 1-2.

    Removes (a) all dates in the vault and (b) the last HORIZON dates before
    the vault, because their 5-day labels are computed from vault prices.
    """
    dates = np.sort(df["date"].unique())
    before_vault = dates[dates < VAULT_START]
    last_clean_date = before_vault[-config.HORIZON - 1]   # label ends before the vault
    return df[df["date"] <= last_clean_date].copy()


def make_folds(dates: np.ndarray, open_vault: bool = False) -> list[dict]:
    """
    Build the list of walk-forward folds from a sorted array of trading dates.

    Each fold is a dict with the train window [train_start, train_end] and the
    test window [test_start, test_end] (all inclusive, all trading dates).
    """
    dates = np.sort(pd.to_datetime(dates))
    last_year = config.LAST_DEV_YEAR
    if open_vault:
        last_year = pd.Timestamp(dates[-1]).year

    folds = []
    for test_year in range(config.FIRST_TEST_YEAR, last_year + 1):
        test_dates = dates[(dates >= pd.Timestamp(f"{test_year}-01-01")) &
                           (dates < pd.Timestamp(f"{test_year + 1}-01-01"))]
        if len(test_dates) == 0:
            continue
        if not open_vault and test_dates[-1] >= VAULT_START:
            raise RuntimeError("This fold would test inside the vault. "
                               "Only the final Part 3 script may do that.")

        # Gap before the test year = purge (HORIZON days) + embargo.
        before = dates[dates < test_dates[0]]
        gap = config.HORIZON + config.EMBARGO_DAYS
        train_end = before[-gap - 1]
        train_start = pd.Timestamp(f"{test_year - config.TRAIN_YEARS}-01-01")
        folds.append({
            "test_year": test_year,
            "train_start": train_start, "train_end": pd.Timestamp(train_end),
            "test_start": pd.Timestamp(test_dates[0]), "test_end": pd.Timestamp(test_dates[-1]),
        })
    return folds


def walk_forward(df: pd.DataFrame,
                 fit_predict: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray],
                 open_vault: bool = False,
                 verbose: bool = True) -> pd.DataFrame:
    """
    Run any model through the walk-forward folds.

    fit_predict(train, test) must train a model on `train` and return one
    prediction per row of `test`. Keeping the model behind this small function
    means Ridge, LightGBM and the hybrid are all tested in exactly the same way.

    Returns the test rows of every fold with a new column "pred".
    """
    data = df if open_vault else dev_data(df)
    folds = make_folds(data["date"].unique(), open_vault=open_vault)
    out = []
    for f in folds:
        train = data[(data["date"] >= f["train_start"]) & (data["date"] <= f["train_end"])]
        train = train.dropna(subset=["y_rank"])
        test = data[(data["date"] >= f["test_start"]) & (data["date"] <= f["test_end"])].copy()
        test["pred"] = fit_predict(train, test)
        test["fold"] = f["test_year"]
        out.append(test)
        if verbose:
            print(f"  fold {f['test_year']}: train {f['train_start'].date()} -> "
                  f"{f['train_end'].date()} ({len(train):,} rows) | test "
                  f"{f['test_start'].date()} -> {f['test_end'].date()} ({len(test):,} rows)")
    return pd.concat(out, ignore_index=True)
