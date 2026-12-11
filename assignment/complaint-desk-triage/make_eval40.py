"""Create a learner-specific balanced eval-40 without exposing the full pool."""

import hashlib
import os
from pathlib import Path

import pandas as pd

from triage import DESKS, LABEL_COLUMN, REQUIRED_COLUMNS, TEXT_COLUMN


def learner_seed(learner_id: str) -> int:
    normalized_id = learner_id.strip().lower()
    digest = hashlib.sha256(normalized_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def main() -> None:
    learner_id = os.environ.get("LEARNER_ID", "").strip()
    if not learner_id:
        raise SystemExit("Set LEARNER_ID to your course learner ID before running this script.")

    pool_path = Path("data/eval_pool.csv")
    if not pool_path.is_file():
        raise SystemExit(f"Course data file not found: {pool_path}")
    pool = pd.read_csv(pool_path)
    missing = REQUIRED_COLUMNS - set(pool.columns)
    if missing:
        raise ValueError(f"{pool_path} is missing required columns: {sorted(missing)}")

    unknown = set(pool[LABEL_COLUMN]) - set(DESKS)
    if unknown:
        raise ValueError(f"Unknown desk labels: {sorted(unknown)}")
    for desk in DESKS:
        desk_rows = pool.loc[pool[LABEL_COLUMN].eq(desk)]
        if len(desk_rows) < 5:
            raise ValueError(f"Need at least five rows for {desk}; found {len(desk_rows)}")

    seed = learner_seed(learner_id)
    sampled = pool.groupby(LABEL_COLUMN, group_keys=False).sample(n=5, random_state=seed)
    output_path = Path("data/eval40.csv")
    sampled.sample(frac=1, random_state=seed).reset_index(drop=True).to_csv(output_path, index=False)
    saved = pd.read_csv(output_path)
    if len(saved) != 40 or not saved[LABEL_COLUMN].value_counts().reindex(DESKS, fill_value=0).eq(5).all():
        raise RuntimeError("Generated eval-40 does not contain exactly five examples per desk.")
    print(f"Wrote {len(saved)} learner-specific rows to {output_path}. Keep this file private.")


if __name__ == "__main__":
    main()
