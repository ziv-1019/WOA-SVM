import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.svm import SVR

from woa import woa_minimize

# Predictors describe the creator, publication year and content category.
NUM_FEATURES = ["log_followers", "year"]
CAT_FEATURES = ["tag", "blogger_tag"]


def build(model):
    numeric = make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler((-1, 1)))
    prep = ColumnTransformer([
        ("num", numeric, NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CAT_FEATURES),
    ])
    return make_pipeline(prep, model)


def evaluate(df, target, n_whales, n_iter, seed=42):
    """Tune on training folds, then compare five regressors on one held-out split."""
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = np.log1p(df[target])
    # Keep posts by the same creator together when author IDs are available.
    groups = df["author_id"] if "author_id" in df else np.arange(len(df))
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    train, test = next(splitter.split(X, y, groups))
    g_train = np.asarray(groups)[train]

    def cv_mse(params):
        C, gamma = 10.0 ** params
        scores = cross_val_score(
            build(SVR(C=C, gamma=gamma)), X.iloc[train], y.iloc[train],
            groups=g_train, cv=GroupKFold(5), scoring="neg_mean_squared_error", n_jobs=-1)
        return -scores.mean()

    # Search in log10 space so each update can span several orders of magnitude.
    best, _, history = woa_minimize(cv_mse, [(-2, 3), (-4, 1)], n_whales, n_iter, seed=seed)
    C, gamma = 10.0 ** best

    models = {
        "Mean baseline": DummyRegressor(),
        "Ridge": Ridge(),
        "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=seed),
        "SVR (default)": SVR(),
        "WOA-SVR": SVR(C=C, gamma=gamma),
    }
    rows = []
    for name, model in models.items():
        pred = build(model).fit(X.iloc[train], y.iloc[train]).predict(X.iloc[test])
        rows.append({
            "target": target, "model": name,
            "MSE": mean_squared_error(y.iloc[test], pred),
            "MAE": mean_absolute_error(y.iloc[test], pred),
            "R2": r2_score(y.iloc[test], pred),
        })
    return rows, history, {"target": target, "C": C, "gamma": gamma}
