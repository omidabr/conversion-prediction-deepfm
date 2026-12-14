"""Data cleaning, time-based split and feature encoding for the Criteo conversion sample."""
import numpy as np
import pandas as pd

TARGET = "Sale"

# Columns that are only known after the conversion happens: using them would leak the answer.
# In this sample product_price is also filled in almost only for clicks that led to a sale
# (non-zero for 12,784 of 13,661 sales but for none of the 86,339 non-sales), so it leaks too.
LEAKAGE = ["SalesAmountInEuro", "time_delay_for_conversion", "product_price"]

CATEGORICAL = [
    "device_type", "partner_id", "product_country", "product_id", "product_brand",
    "product_age_group", "product_gender", "audience_id",
    "product_category(1)", "product_category(2)", "product_category(3)",
    "product_category(4)", "product_category(5)", "product_category(6)",
]
NUMERIC = ["log_clicks_1week", "clicks_missing", "title_tokens", "hour"]


def load(path):
    df = pd.read_csv(path, dtype=str)
    df[TARGET] = df[TARGET].astype(int)
    df["click_timestamp"] = pd.to_datetime(df["click_timestamp"])
    return df.sort_values("click_timestamp", kind="stable").reset_index(drop=True)


def add_features(df):
    """Numeric features. In this dataset -1 marks a missing value."""
    out = df.copy()
    clicks = out["nb_clicks_1week"].astype(float)
    out["clicks_missing"] = (clicks < 0).astype(float)
    out["log_clicks_1week"] = np.log1p(clicks.clip(lower=0))
    title = out["product_title"].fillna("-1")
    out["title_tokens"] = title.where(title != "-1", "").str.split().str.len().astype(float)
    out["hour"] = out["click_timestamp"].dt.hour.astype(float)
    return out


def time_split(df, train_frac=0.7, valid_frac=0.1):
    """Earliest clicks for training, the next ones for validation, the latest for testing."""
    n = len(df)
    a, b = int(n * train_frac), int(n * (train_frac + valid_frac))
    return df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy()


class CategoryEncoder:
    """Maps each categorical value to an integer, learnt on the training set only.

    Values seen fewer than `min_count` times in training, and values never seen in
    training, share one 'rare/unseen' index per field. Missing (-1) keeps its own index.
    """

    def __init__(self, columns, min_count=5):
        self.columns, self.min_count = columns, min_count

    def fit(self, df):
        self.vocab, self.offsets, start = {}, [], 0
        for col in self.columns:
            counts = df[col].value_counts()
            kept = counts[counts >= self.min_count].index.tolist()
            # index 0 of each field = rare or unseen value
            self.vocab[col] = {v: i + 1 for i, v in enumerate(kept)}
            self.offsets.append(start)
            start += len(kept) + 1
        self.n_categories = start
        return self

    def transform(self, df):
        cols = [df[c].map(self.vocab[c]).fillna(0).astype(int).to_numpy() + off
                for c, off in zip(self.columns, self.offsets)]
        return np.stack(cols, axis=1)

    def field_sizes(self):
        return {c: len(self.vocab[c]) + 1 for c in self.columns}


def standardise(train, *others):
    mean, std = train.mean(axis=0), train.std(axis=0) + 1e-6
    return [(x - mean) / std for x in (train, *others)]
