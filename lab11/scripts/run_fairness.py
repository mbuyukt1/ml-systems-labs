from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.fairness import compute_disparities, compute_group_metrics, compute_reweighting_weights

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income",
]

TRAIN_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
TEST_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"


def load_adult_dataframe(data_dir: Path) -> pd.DataFrame:
    data_dir.mkdir(parents=True, exist_ok=True)
    train_path = data_dir / "adult.data"
    test_path = data_dir / "adult.test"

    if not train_path.exists():
        urllib.request.urlretrieve(TRAIN_URL, train_path)
    if not test_path.exists():
        urllib.request.urlretrieve(TEST_URL, test_path)

    df_train = pd.read_csv(train_path, names=COLUMNS, sep=r",\s*", engine="python", na_values="?")
    df_test = pd.read_csv(
        test_path, names=COLUMNS, sep=r",\s*", engine="python", na_values="?", skiprows=1
    )
    df_test["income"] = df_test["income"].astype(str).str.replace(".", "", regex=False).str.strip()

    df = pd.concat([df_train, df_test], ignore_index=True).dropna().reset_index(drop=True)
    df["label"] = (df["income"].str.strip() == ">50K").astype(int)
    df["sex"] = df["sex"].astype(str).str.strip()
    df["race"] = df["race"].astype(str).str.strip()
    return df


def prepare_features(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    sensitive_df = df[["sex", "race"]].copy()
    feature_df = df.drop(columns=["income", "label", "sex", "race"])

    cat_cols = feature_df.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = [c for c in feature_df.columns if c not in cat_cols]

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    x_cat = encoder.fit_transform(feature_df[cat_cols]) if cat_cols else np.empty((len(df), 0))
    x_num = feature_df[num_cols].to_numpy(dtype=np.float64)

    X = np.hstack([x_num, x_cat])
    y = df["label"].to_numpy(dtype=int)
    return X, y, sensitive_df


def main() -> None:
    df = load_adult_dataframe(ROOT / "data" / "adult")
    X, y, sens = prepare_features(df)

    idx_train, idx_test = train_test_split(
        np.arange(len(y)), test_size=0.3, random_state=42, stratify=y
    )

    X_train, y_train = X[idx_train], y[idx_train]
    X_test, y_test = X[idx_test], y[idx_test]

    clf_base = LogisticRegression(max_iter=1000)
    clf_base.fit(X_train, y_train)
    pred_base = clf_base.predict(X_test)

    # Reweighting uses sex as the primary mitigation attribute (evaluation reports both sex & race).
    w_train = compute_reweighting_weights(y_train, sens.iloc[idx_train]["sex"].to_numpy())
    clf_rw = LogisticRegression(max_iter=1000)
    clf_rw.fit(X_train, y_train, sample_weight=w_train)
    pred_rw = clf_rw.predict(X_test)

    report = {
        "overall_accuracy": {
            "baseline": float(accuracy_score(y_test, pred_base)),
            "reweighted": float(accuracy_score(y_test, pred_rw)),
        },
        "by_attribute": {},
    }

    for attr in ["sex", "race"]:
        g_test = sens.iloc[idx_test][attr].to_numpy()
        base_groups = compute_group_metrics(y_test, pred_base, g_test)
        rw_groups = compute_group_metrics(y_test, pred_rw, g_test)

        report["by_attribute"][attr] = {
            "baseline": {
                "groups": base_groups,
                "disparities": compute_disparities(base_groups),
            },
            "reweighted": {
                "groups": rw_groups,
                "disparities": compute_disparities(rw_groups),
            },
        }

    out_dir = ROOT / "runs" / "step3_fairness"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fairness_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()