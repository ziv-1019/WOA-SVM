import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from models import evaluate
from preprocess import load_data


def main():
    parser = argparse.ArgumentParser(
        description="Compare WOA-tuned support vector regression with four baselines.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", required=True, help="CSV with one row per vlog")
    parser.add_argument("--out", default="outputs", help="Directory for tables and the convergence plot")
    parser.add_argument("--whales", type=int, default=15, help="Candidate parameter pairs per population")
    parser.add_argument("--iters", type=int, default=30, help="Population updates per target")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_data(args.data)

    cols = ["followers", "shares", "interaction"]
    for method in ("pearson", "spearman"):
        df[cols].corr(method=method).to_csv(out / f"corr_{method}.csv")
    for target in ("shares", "interaction"):
        df.nlargest(200, target)["tag"].value_counts().to_csv(out / f"top200_tags_{target}.csv")

    metrics, params = [], []
    plt.figure()
    for target in ("shares", "interaction"):
        rows, history, best = evaluate(df, target, args.whales, args.iters)
        metrics += rows
        params.append(best)
        plt.plot(history, label=target)
    plt.xlabel("Iteration")
    plt.ylabel("Best CV MSE")
    plt.legend()
    plt.savefig(out / "woa_convergence.png", dpi=150)

    table = pd.DataFrame(metrics)
    table.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(params).to_csv(out / "best_params.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
