"""
Shared data pipeline: load -> clean -> split -> price classes -> feature engineering.
Used by every model (ID3, Naive Bayes, SVM, neural network) and by the app.

Leakage rule used everywhere: cleaning rules and feature formulas are FIXED
(nothing is learned), so they may be applied before the split. Anything that IS
learned from data (price cut points, bins, scalers, model weights) is fitted on
the TRAIN set only.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def load_raw(path=None):
    """Read the raw Ames CSV (1450 rows, 14 columns incl. 3 empty Excel columns)."""
    return pd.read_csv(path or C.DATA_FILE)


def clean(df, verbose=True):
    """Fixed cleaning rules (same as Assignments 1, 2 and 4). Returns (clean_df, log)."""
    log = {"rows_start": len(df)}

    junk = [c for c in df.columns if c.startswith("Unnamed")]
    df = df.drop(columns=junk)
    log["junk_columns"] = junk

    log["missing"] = int(df.isna().sum().sum())
    df = df.dropna()

    cols = [c for c in df.columns if c != "Id"]
    log["duplicates"] = int(df.duplicated(subset=cols).sum())
    df = df.drop_duplicates(subset=cols)

    zero_rooms = (df["TotalBath"] == 0) | (df["TotalBedroom"] == 0)
    bad_floor = df["FirstFlrSF"] > df["GrLivArea"]
    negative = (df[["LotArea", "TotalBsmtSF", "FirstFlrSF", "GrLivArea"]] < 0).any(axis=1)
    log["zero_rooms_ids"] = df.loc[zero_rooms, "Id"].tolist()
    log["bad_floor"] = int(bad_floor.sum())
    log["negative"] = int(negative.sum())
    df = df[~(zero_rooms | bad_floor | negative)]

    big = df["GrLivArea"] > C.MAX_LIVING_AREA
    log["big_houses"] = int(big.sum())
    df = df[~big]

    log["lotarea_max"] = int(df["LotArea"].max())   # very large lots are kept on purpose
    df = df.reset_index(drop=True)
    log["rows_end"] = len(df)

    if verbose:
        print(f"Empty junk columns removed : {junk}")
        print(f"Missing values             : {log['missing']}")
        print(f"Duplicate rows             : {log['duplicates']}")
        print(f"0 bathrooms or 0 bedrooms  : {len(log['zero_rooms_ids'])} (Ids {log['zero_rooms_ids']})")
        print(f"1st floor > living area    : {log['bad_floor']}   negative areas: {log['negative']}")
        print(f"GrLivArea > {C.MAX_LIVING_AREA} sq ft      : {log['big_houses']}")
        print(f"Rows: {log['rows_start']} -> {log['rows_end']}")
    return df, log


def split(df, verbose=True):
    """60 / 20 / 20 split with random_state = 42 (identical in every assignment)."""
    train, test = train_test_split(df, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE)
    train, val = train_test_split(train, test_size=C.VAL_SIZE_OF_REST, random_state=C.RANDOM_STATE)
    if verbose:
        print(f"Train: {len(train)} | Validation: {len(val)} | Test: {len(test)}")
    return train.copy(), val.copy(), test.copy()


def to_class(price, low_cut, high_cut):
    if price <= low_cut:
        return "Low"
    if price <= high_cut:
        return "Medium"
    return "High"


def add_target(train, val, test, verbose=True):
    """SalePrice -> Low / Medium / High, cut at the 33rd / 67th percentile of TRAIN prices."""
    low_cut = float(train["SalePrice"].quantile(1 / 3))
    high_cut = float(train["SalePrice"].quantile(2 / 3))
    for d in (train, val, test):
        d["PriceClass"] = d["SalePrice"].apply(to_class, args=(low_cut, high_cut))
    counts = train["PriceClass"].value_counts().reindex(C.CLASSES)
    if verbose:
        print(f"Low <= {low_cut:,.0f} < Medium <= {high_cut:,.0f} < High")
        print("Train houses per class:", counts.to_dict())
    return {"low_cut": low_cut, "high_cut": high_cut,
            "train_counts": {k: int(v) for k, v in counts.items()}}


def add_features(d):
    """Fixed formulas: HouseAge, TotalSF, HasBasement (1 = yes, 0 = no)."""
    d = d.copy()
    d["HouseAge"] = C.REFERENCE_YEAR - d["YearBuilt"]
    d["TotalSF"] = d["TotalBsmtSF"] + d["GrLivArea"]
    d["HasBasement"] = np.where(d["TotalBsmtSF"] > 0, 1, 0)
    return d


def raw_inputs_to_features(inputs):
    """For the app: one dict of the 8 raw inputs -> one-row DataFrame with the 9 features."""
    row = pd.DataFrame([{k: inputs[k] for k in C.RAW_INPUTS}])
    return add_features(row)[C.FEATURES]


def prepare(path=None, verbose=True):
    """Whole shared pipeline. Returns a dict with train / val / test and all logs."""
    raw = load_raw(path)
    df, clean_log = clean(raw, verbose)
    train, val, test = split(df, verbose)
    cuts = add_target(train, val, test, verbose)
    train, val, test = add_features(train), add_features(val), add_features(test)
    return {"raw_shape": list(raw.shape), "clean_log": clean_log, "cuts": cuts,
            "train": train, "val": val, "test": test}
