# WOA-SVM for vlog engagement

How well do creator and content features predict shares and interactions on Xiaohongshu vlogs? This project uses the Whale Optimization Algorithm (WOA) to tune support vector regression (SVR) and compares it with four baselines on the same held-out creators.

## Run the demo

From the repository root, generate 400 synthetic posts and fit both targets.

```sh
python -m pip install -r requirements.txt
python src/make_demo_data.py
python src/run.py --data data/demo.csv
```

For a shorter search, add `--whales 4 --iters 5` to the last command. To use a different dataset, follow the [CSV guide](data/README.md).

## How the search works

1. [Prepare the features](src/preprocess.py). Use follower count, publication year, content category and creator category. Predict shares and a weighted interaction score, `(likes + collects + 4 × comments) / 6`, in separate models.
2. [Split by creator](src/models.py). Reserve 30% of creator IDs for testing. Fit the numeric transformations and one-hot encoder within each training fold.
3. [Tune the RBF kernel](src/woa.py). Start with 15 candidate pairs and update them for 30 iterations. Search for `C` from 0.01 to 1,000 and `gamma` from 0.0001 to 10 on logarithmic scales. The objective is mean squared error over five grouped validation folds.

## Demo results

Test mean squared error on the synthetic data, measured after applying `log1p` to each target. Lower values indicate smaller errors.

| Model | Shares | Interaction |
| --- | ---: | ---: |
| Mean baseline | 2.2987 | 1.8189 |
| Ridge regression | **1.6581** | **1.0335** |
| Random forest | 1.7074 | 1.1444 |
| Default SVR | 1.7317 | 1.2140 |
| WOA-tuned SVR | 1.7599 | 1.0685 |

Tuning reduced the interaction error from 1.2140 to 1.0685. For shares, the default SVR scored slightly better. Ridge regression had the lowest error on both targets.

[The runner](src/run.py) writes the comparison to `outputs/metrics.csv`, the selected parameters to `outputs/best_params.csv` and the search history to `outputs/woa_convergence.png`. It also exports correlation matrices and tag counts for the top 200 posts by each target.
