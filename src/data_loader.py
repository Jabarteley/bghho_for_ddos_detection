"""Data loading utilities for CICIoT2023-style CSV files."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from . import config
except ImportError:  # pragma: no cover - supports direct script execution
    import config


LABEL_CANDIDATES = [
    "Label",
    "label",
    "Attack_type",
    "attack_type",
    "Attack Type",
    "attack type",
    "Category",
    "category",
    "Class",
    "class",
    "Traffic Type",
    "traffic_type",
]


def _detect_label_column(columns: list[str]) -> str | None:
    normalized = {column.strip().lower(): column for column in columns}
    for candidate in LABEL_CANDIDATES:
        match = normalized.get(candidate.lower())
        if match is not None:
            return match
    return None


def _binary_label_for_sampling(label: object) -> int | None:
    value = str(label).strip()
    lowered = value.lower()
    if lowered in {"benigntraffic", "benign"}:
        return 0
    if "ddos" in lowered:
        return 1
    return None


def _sample_dataframe(df: pd.DataFrame, sample_size: int, random_state: int) -> pd.DataFrame:
    """Sample with stratification on binary Benign/DDoS labels when possible."""
    if sample_size >= len(df):
        print(f"SAMPLE_SIZE={sample_size} is greater than or equal to loaded rows; using all rows.")
        return df

    label_column = _detect_label_column(list(df.columns))
    if label_column is not None:
        binary_labels = df[label_column].map(_binary_label_for_sampling)
        valid_mask = binary_labels.notna()
        if valid_mask.sum() >= sample_size and binary_labels[valid_mask].nunique() == 2:
            try:
                sampled, _ = train_test_split(
                    df.loc[valid_mask],
                    train_size=sample_size,
                    random_state=random_state,
                    stratify=binary_labels.loc[valid_mask],
                )
                print(f"Applied stratified sample of {sample_size} Benign/DDoS rows.")
                return sampled.reset_index(drop=True)
            except ValueError as exc:
                print(f"Stratified sampling failed ({exc}); falling back to random sampling.")

    print(f"Applied random sample of {sample_size} rows.")
    return df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)


def _load_sampled_csv_files(
    csv_files: list[Path],
    sample_size: int,
    random_state: int,
) -> pd.DataFrame:
    """Load a bounded candidate sample from each CSV, then apply the final sample."""
    per_file_sample = max(1, math.ceil((sample_size / len(csv_files)) * 2))
    frames: list[pd.DataFrame] = []

    print(
        "SAMPLE_SIZE is enabled; loading a bounded sample from each CSV before combining "
        "to reduce memory usage."
    )
    print("Loading CSV files:")
    for file_index, csv_file in enumerate(csv_files):
        print(f"  - {csv_file.name}")
        frame = pd.read_csv(csv_file, low_memory=False)
        frame.columns = frame.columns.str.strip()

        if len(frame) > per_file_sample:
            frame = frame.sample(
                n=per_file_sample,
                random_state=random_state + file_index,
            )
        frames.append(frame)

    combined_candidates = pd.concat(frames, axis=0, ignore_index=True)
    combined_candidates.columns = combined_candidates.columns.str.strip()
    print(f"Combined sampled candidate shape: {combined_candidates.shape}")
    return _sample_dataframe(combined_candidates, sample_size, random_state)


def load_csv_files(dataset_dir: str | Path) -> pd.DataFrame:
    """Load and combine all CSV files from a dataset directory.

    The optional sample size is controlled by config.SAMPLE_SIZE.
    """
    dataset_path = Path(dataset_dir)
    csv_files = sorted(dataset_path.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in '{dataset_path}'. Place one or more CICIoT2023 CSV files "
            "inside the dataset directory before running the project."
        )

    sample_size = config.SAMPLE_SIZE
    if sample_size is not None:
        if not isinstance(sample_size, int) or sample_size <= 0:
            raise ValueError("SAMPLE_SIZE must be None or a positive integer.")
        try:
            combined = _load_sampled_csv_files(csv_files, sample_size, config.RANDOM_STATE)
            print(f"Sampled dataset shape: {combined.shape}")
            return combined
        except MemoryError as exc:
            raise MemoryError(
                "Memory error while sampling CSV files. Try reducing SAMPLE_SIZE in src/config.py "
                "or run the project on a machine with more RAM."
            ) from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Failed to parse a CSV file: {exc}") from exc

    frames: list[pd.DataFrame] = []
    print("SAMPLE_SIZE is None; loading all CSV files. This may require substantial RAM.")
    print("Loading CSV files:")
    try:
        for csv_file in csv_files:
            print(f"  - {csv_file.name}")
            frame = pd.read_csv(csv_file, low_memory=False)
            frame.columns = frame.columns.str.strip()
            frames.append(frame)
    except MemoryError as exc:
        raise MemoryError(
            "Memory error while loading CSV files. Try setting SAMPLE_SIZE in src/config.py "
            "or run the project on a machine with more RAM."
        ) from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Failed to parse a CSV file: {exc}") from exc

    combined = pd.concat(frames, axis=0, ignore_index=True)
    combined.columns = combined.columns.str.strip()
    print(f"Combined dataset shape: {combined.shape}")

    return combined
