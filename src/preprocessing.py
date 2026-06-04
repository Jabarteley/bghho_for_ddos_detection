"""Preprocessing for binary DDoS detection using CICIoT2023-style data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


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

DROP_COLUMNS = [
    "Flow ID",
    "Source IP",
    "Src IP",
    "Destination IP",
    "Dst IP",
    "Timestamp",
    "SimillarHTTP",
    "ProtocolName",
    "Attack_type",
    "attack_type",
    "Category",
    "category",
]


def detect_label_column(df: pd.DataFrame) -> str:
    """Detect the label column from common CICIoT2023 label names."""
    normalized = {column.strip().lower(): column for column in df.columns}
    for candidate in LABEL_CANDIDATES:
        match = normalized.get(candidate.lower())
        if match is not None:
            return match
    raise ValueError(
        "No label column found. The dataset must contain one of: "
        + ", ".join(LABEL_CANDIDATES)
    )


def _map_binary_label(label: object) -> int | float:
    value = str(label).strip()
    lowered = value.lower()
    if lowered in {"benigntraffic", "benign"}:
        return 0
    if "ddos" in lowered:
        return 1
    return np.nan


def _remove_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    duplicate_mask = df.T.duplicated()
    if duplicate_mask.any():
        duplicate_count = int(duplicate_mask.sum())
        print(f"Removed {duplicate_count} duplicate feature column(s).")
    return df.loc[:, ~duplicate_mask]


def preprocess_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Clean, filter, scale, and split CICIoT2023 binary DDoS data."""
    print(f"Original dataset shape: {df.shape}")
    df = df.copy()
    df.columns = df.columns.str.strip()

    label_column = detect_label_column(df)
    if label_column != "Label":
        df = df.rename(columns={label_column: "Label"})

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(axis=0)

    labels = df["Label"].astype(str).str.strip()
    keep_mask = labels.str.lower().isin(["benigntraffic", "benign"]) | labels.str.contains(
        "DDoS", case=False, na=False
    )
    df = df.loc[keep_mask].copy()
    print(f"Dataset shape after filtering Benign and DDoS only: {df.shape}")

    if df.empty:
        raise ValueError(
            "No Benign or DDoS rows found after filtering. Check that the label values match "
            "CICIoT2023-style labels such as BenignTraffic, Benign, or DDoS-*."
        )

    df["Label"] = df["Label"].map(_map_binary_label)
    df = df.dropna(subset=["Label"])
    df["Label"] = df["Label"].astype(int)

    benign_count = int((df["Label"] == 0).sum())
    ddos_count = int((df["Label"] == 1).sum())
    print(f"Benign records: {benign_count}")
    print(f"DDoS records: {ddos_count}")

    if benign_count == 0 or ddos_count == 0:
        raise ValueError("Both Benign and DDoS records are required for binary classification.")

    columns_to_drop = [column for column in DROP_COLUMNS if column in df.columns and column != "Label"]
    df = df.drop(columns=columns_to_drop, errors="ignore")

    y = df["Label"].to_numpy()
    X = df.drop(columns=["Label"], errors="ignore")
    original_feature_count = X.shape[1]
    print(f"Number of original features: {original_feature_count}")

    X = X.select_dtypes(include=[np.number])
    if X.empty:
        raise ValueError("No numeric features found after cleaning. Check the dataset feature columns.")

    nunique = X.nunique(dropna=False)
    constant_columns = nunique[nunique <= 1].index.tolist()
    if constant_columns:
        print(f"Removed {len(constant_columns)} constant feature column(s).")
        X = X.drop(columns=constant_columns)

    X = _remove_duplicate_columns(X)
    if X.empty:
        raise ValueError("No numeric features remain after removing constant and duplicate columns.")

    feature_names = list(X.columns)
    print(f"Number of numeric features after cleaning: {len(feature_names)}")

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    return X_train, X_test, y_train, y_test, feature_names, scaler
