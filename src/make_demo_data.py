"""Generate 400 synthetic vlog records with a fixed random seed."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
n = 400
followers = rng.lognormal(8, 2, n).astype(int)
base = followers ** 0.4 * rng.lognormal(1, 1, n)
pd.DataFrame({
    "publish_time": pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 1800, n), "D"),
    "tag": rng.choice(["情侣", "旅行", "成长", "学习", "工作", "假期"], n),
    "blogger_tag": rng.choice(["学生", "职场", "生活"], n),
    "followers": followers,
    "likes": (base * 10).astype(int),
    "collects": (base * 3 * rng.lognormal(0, .5, n)).astype(int),
    "comments": (base * rng.lognormal(0, .5, n)).astype(int),
    "shares": (base * 2 * rng.lognormal(0, .7, n)).astype(int),
    "author_id": rng.integers(0, 300, n),
}).to_csv("data/demo.csv", index=False)
