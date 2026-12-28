# Vlog data

Use a UTF-8 CSV with one row per post. The [demo generator](../src/make_demo_data.py) writes a 400-row example to `data/demo.csv`.

| Column | Meaning | Example |
| --- | --- | --- |
| `publish_time` | Publication date or timestamp | `2024-03-15` |
| `tag` | Primary content category | `Travel` |
| `blogger_tag` | Creator category | `Student` |
| `followers` | Creator's follower count | `12000` |
| `likes` | Likes on the post | `840` |
| `collects` | Saves or bookmarks | `72` |
| `comments` | Comments | `33` |
| `shares` | Shares | `41` |
| `author_id` | Optional anonymous creator ID, shared across that creator's posts | `creator_042` |

## How the pipeline reads a row

[Preprocessing](../src/preprocess.py) removes duplicate rows and parses counts with commas, trailing plus signs and Chinese units for ten thousand and one hundred million. Rows need all four engagement counts. Missing category values receive an unknown label.

The model uses the publication year, the natural log of one plus the follower count, and both categories. In the example above, the two targets are 41 shares and an interaction score of `(840 + 72 + 4 × 33) / 6 = 174`.

## Evaluation groups

Include a stable, nonempty `author_id` for each row to keep all posts by a creator in the same split. Without this column, each row forms a separate group. Five-fold cross-validation requires at least five groups in the training set.

Run `python src/run.py --data data/posts.csv` from the [repository root](../README.md) to analyze a local file.
