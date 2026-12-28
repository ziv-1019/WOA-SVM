import numpy as np
import pandas as pd

NUMERIC = ["followers", "likes", "collects", "comments", "shares"]
CATEGORICAL = ["tag", "blogger_tag"]


def parse_count(value):
    """Parse counts such as '1.2万' (12,000) and return NaN for invalid entries."""
    text = str(value).strip().replace(",", "").rstrip("+")
    unit = 1
    for suffix, factor in (("万", 1e4), ("亿", 1e8)):
        if text.endswith(suffix):
            text, unit = text[: -len(suffix)], factor
    try:
        return float(text) * unit
    except ValueError:
        return np.nan


def load_data(path):
    df = pd.read_csv(path).drop_duplicates().reset_index(drop=True)
    for col in NUMERIC:
        df[col] = df[col].map(parse_count)
    # Both targets use the same set of complete engagement records.
    df = df.dropna(subset=["likes", "collects", "comments", "shares"]).reset_index(drop=True)
    for col in CATEGORICAL:
        df[col] = df[col].fillna("未知").astype(str)
    df["year"] = pd.to_datetime(df["publish_time"], errors="coerce").dt.year
    # Each comment carries four times the weight of a like or save.
    df["interaction"] = (df["likes"] + df["collects"] + 4 * df["comments"]) / 6
    df["log_followers"] = np.log1p(df["followers"])
    return df
