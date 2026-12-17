"""
Data loading and train/test splitting.

Every later step imports from here, so all of them use the same data
and the same split. See docs/02_concepts.md for the reasoning behind each choice.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = PROJECT_ROOT / "splits"

TARGET = "label"           # our name for the target column
POSITIVE_CLASS = ">50K"    # label = 1 means income above $50K


def load_adult(drop_exact_duplicates: bool = True) -> pd.DataFrame:
    """
    Load the Adult (Census Income) dataset from OpenML.

    Returns a DataFrame with the 14 feature columns plus `label` (0 or 1).

    - version=2 is pinned so the data can't silently change underneath us.
    - The download is cached in ~/scikit_learn_data (a short path, which
      avoids Windows' path-length limit), so it only downloads once.
    - Exact duplicate rows (same features AND same label) are dropped BEFORE
      splitting. Otherwise one copy could land in train and the other in test,
      and the model would be tested on a row it already saw (leakage).
    """
    raw = fetch_openml("adult", version=2, as_frame=True).frame

    df = raw.rename(columns={"class": TARGET})
    df[TARGET] = (df[TARGET] == POSITIVE_CLASS).astype(int)

    if drop_exact_duplicates:
        df = df.drop_duplicates()

    # Give every row a stable ID. The split file stores these IDs, so the
    # split stays the same even if row order changes in a future pandas version.
    df = df.reset_index(drop=True)
    df.index.name = "row_id"
    return df


def make_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> dict:
    """
    Stratified train/test split, saved to splits/adult_seed{seed}.json.

    Stratified = the positive-class rate is (almost) identical in train and test.
    The file is committed to git, so the exact split is recorded permanently.
    If the file already exists we LOAD it instead of re-splitting, which
    guarantees every step of the project sees the same test set.
    """
    path = SPLITS_DIR / f"adult_seed{seed}.json"

    if path.exists():
        split = json.loads(path.read_text())
    else:
        train_ids, test_ids = train_test_split(
            df.index.to_numpy(),
            test_size=test_size,
            stratify=df[TARGET],
            random_state=seed,
        )
        # Only test IDs are saved; train is "everything else". Keeps the file small.
        split = {
            "seed": seed,
            "test_size": test_size,
            "n_rows": len(df),
            "test_ids": sorted(int(i) for i in test_ids),
        }
        SPLITS_DIR.mkdir(exist_ok=True)
        path.write_text(json.dumps(split))

    if split["n_rows"] != len(df):
        raise ValueError(
            f"Split file expects {split['n_rows']} rows but data has {len(df)}. "
            "Did the loading options change? Delete the split file only if you "
            "intend to create a new test set."
        )
    test_set = set(split["test_ids"])
    split["train_ids"] = [i for i in df.index if i not in test_set]
    return split


def get_train_test(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience: load the data and return (train_df, test_df)."""
    df = load_adult()
    split = make_split(df, seed=seed)
    return df.loc[split["train_ids"]], df.loc[split["test_ids"]]
