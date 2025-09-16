import argparse
import os
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import BernoulliNB
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT
REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPO_ROOT / "figures"


def ensure_output_dirs() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


ADULT_COLUMNS: List[str] = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]

CATEGORICAL_COLUMNS: List[str] = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]

NUMERIC_COLUMNS: List[str] = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]

TARGET_COLUMN = "income"
TARGET_POSITIVE = ">50K"
TARGET_NEGATIVE = "<=50K"
TARGET_ORDER = [TARGET_NEGATIVE, TARGET_POSITIVE]


def _strip_strings_in_df(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.strip()
    return df


def load_adult_dataset() -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_path = DATA_DIR / "adult.data"
    test_path = DATA_DIR / "adult.test"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("adult.data and adult.test must exist in the repository root")

    # Read train
    train_df = pd.read_csv(
        train_path,
        names=ADULT_COLUMNS,
        na_values=["?"],
        skipinitialspace=True,
        header=None,
    )

    # Read test (first line is a header/comment in UCI distribution)
    test_df = pd.read_csv(
        test_path,
        names=ADULT_COLUMNS,
        na_values=["?"],
        skipinitialspace=True,
        header=None,
        skiprows=1,
    )

    # Clean whitespace
    train_df = _strip_strings_in_df(train_df)
    test_df = _strip_strings_in_df(test_df)

    # Normalize target labels: remove trailing '.' in test, ensure consistent values
    for df in (train_df, test_df):
        df[TARGET_COLUMN] = df[TARGET_COLUMN].str.replace(".", "", regex=False)
        df[TARGET_COLUMN] = df[TARGET_COLUMN].str.strip()
        # Ensure only the two expected labels
        df[TARGET_COLUMN] = df[TARGET_COLUMN].map(lambda x: TARGET_POSITIVE if x == TARGET_POSITIVE else TARGET_NEGATIVE)

    # Remove rows with any unknowns (NaN from '?')
    train_df = train_df.dropna().reset_index(drop=True)
    test_df = test_df.dropna().reset_index(drop=True)

    return train_df, test_df


class MeanBinarizer(BaseEstimator, TransformerMixin):
    """Binarize each numerical feature using its train-set mean threshold.

    For feature j, output 1 if x_j >= mean_j else 0.
    """

    def __init__(self):
        self.means_: Optional[np.ndarray] = None

    def fit(self, X, y=None):
        X_arr = np.asarray(X)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        self.means_ = np.nanmean(X_arr, axis=0)
        return self

    def transform(self, X):
        if self.means_ is None:
            raise RuntimeError("MeanBinarizer must be fitted before calling transform().")
        X_arr = np.asarray(X)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        return (X_arr >= self.means_).astype(int)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            if self.means_ is None:
                return np.array([])
            return np.array([f"num_bin_{i}" for i in range(len(self.means_))])
        return np.array(list(input_features))


def build_preprocessor_step1() -> ColumnTransformer:
    # Only categorical columns, one-hot encode
    categorical = CATEGORICAL_COLUMNS
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return preprocessor


def build_preprocessor_step2() -> ColumnTransformer:
    categorical = CATEGORICAL_COLUMNS
    numeric = NUMERIC_COLUMNS
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
            ("num", MeanBinarizer(), numeric),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return preprocessor


def get_feature_names_from_column_transformer(ct: ColumnTransformer) -> List[str]:
    # After fitting, extract names from each transformer
    feature_names: List[str] = []
    for name, transformer, columns in ct.transformers_:
        if name == "remainder" and transformer == "drop":
            continue
        if hasattr(transformer, "get_feature_names_out"):
            names = transformer.get_feature_names_out(columns)
            names = [f"{name}__{n}" for n in names]
            feature_names.extend(names)
        else:
            # Fallback: use columns list directly
            cols = columns if isinstance(columns, list) else list(columns)
            names = [f"{name}__{c}" for c in cols]
            feature_names.extend(names)
    return feature_names


def compute_per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str]) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    # cm[i, j] is count of true label i predicted as j
    metrics: List[Dict[str, float]] = []
    for i, label in enumerate(labels):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # recall
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tpr
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        support = tp + fn
        metrics.append({
            "class": label,
            "TPR": tpr,
            "FPR": fpr,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "Support": support,
        })
    return pd.DataFrame(metrics)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str], title: str, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"true:{l}" for l in labels], columns=[f"pred:{l}" for l in labels])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def run_step1(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    ensure_output_dirs()

    # Keep only categorical features as specified; drop numeric columns
    features = CATEGORICAL_COLUMNS
    X_train = train_df[features]
    y_train = train_df[TARGET_COLUMN].values
    X_test = test_df[features]
    y_test = test_df[TARGET_COLUMN].values

    preprocessor = build_preprocessor_step1()

    # Decision Tree
    tree_clf = DecisionTreeClassifier(random_state=42)
    tree_pipe = Pipeline(steps=[("prep", preprocessor), ("clf", tree_clf)])
    tree_pipe.fit(X_train, y_train)
    y_pred_tree = tree_pipe.predict(X_test)

    tree_metrics = compute_per_class_metrics(y_test, y_pred_tree, TARGET_ORDER)
    tree_metrics.to_csv(REPORTS_DIR / "step1_decision_tree_metrics.csv", index=False)
    plot_confusion_matrix(y_test, y_pred_tree, TARGET_ORDER, "Step 1 - Decision Tree Confusion Matrix", FIGURES_DIR / "step1_decision_tree_confusion.png")

    # Naive Bayes (Bernoulli for one-hot features)
    nb_clf = BernoulliNB()
    nb_pipe = Pipeline(steps=[("prep", preprocessor), ("clf", nb_clf)])
    nb_pipe.fit(X_train, y_train)
    y_pred_nb = nb_pipe.predict(X_test)

    nb_metrics = compute_per_class_metrics(y_test, y_pred_nb, TARGET_ORDER)
    nb_metrics.to_csv(REPORTS_DIR / "step1_naive_bayes_metrics.csv", index=False)
    plot_confusion_matrix(y_test, y_pred_nb, TARGET_ORDER, "Step 1 - Naive Bayes Confusion Matrix", FIGURES_DIR / "step1_naive_bayes_confusion.png")

    # Also save textual classification reports for reference
    with open(REPORTS_DIR / "step1_classification_reports.txt", "w", encoding="utf-8") as f:
        f.write("Decision Tree\n")
        f.write(classification_report(y_test, y_pred_tree, labels=TARGET_ORDER))
        f.write("\n\nNaive Bayes\n")
        f.write(classification_report(y_test, y_pred_nb, labels=TARGET_ORDER))


def run_kmeans(train_df: pd.DataFrame) -> None:
    preprocessor = build_preprocessor_step2()
    X_train = train_df[CATEGORICAL_COLUMNS + NUMERIC_COLUMNS]
    y_train = train_df[TARGET_COLUMN].values  # not used by kmeans

    # Fit preprocessor and transform
    X_train_trans = preprocessor.fit_transform(X_train)
    feature_names = get_feature_names_from_column_transformer(preprocessor)

    for k in [3, 5, 10]:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_train_trans)
        centroids = km.cluster_centers_
        centroids_df = pd.DataFrame(centroids, columns=feature_names)
        centroids_df.to_csv(REPORTS_DIR / f"kmeans_k{k}_centroids.csv", index=False)


def run_knn_last10(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    preprocessor = build_preprocessor_step2()
    features = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
    X_train = train_df[features]
    y_train = train_df[TARGET_COLUMN].values
    X_test = test_df[features]
    y_test = test_df[TARGET_COLUMN].values

    # Fit on full test before slicing to mimic real scenario of fitting transformers only on train
    pipe_base = Pipeline(steps=[("prep", preprocessor)])
    X_train_trans = pipe_base.fit_transform(X_train)
    X_test_trans = pipe_base.transform(X_test)

    last10_idx = np.arange(len(X_test_trans) - 10, len(X_test_trans))
    X_last10 = X_test_trans[last10_idx]
    y_last10 = y_test[last10_idx]

    records: List[Dict[str, float]] = []
    for k in [3, 5, 10]:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train_trans, y_train)
        y_pred = knn.predict(X_last10)
        acc = accuracy_score(y_last10, y_pred)
        records.append({"k": k, "last10_accuracy": acc})

    pd.DataFrame(records).to_csv(REPORTS_DIR / "knn_last10_accuracy.csv", index=False)


def run_svm(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    preprocessor = build_preprocessor_step2()
    features = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
    X_train = train_df[features]
    y_train = train_df[TARGET_COLUMN].values
    X_test = test_df[features]
    y_test = test_df[TARGET_COLUMN].values

    svm = LinearSVC(max_iter=5000)
    pipe = Pipeline(steps=[("prep", preprocessor), ("clf", svm)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    with open(REPORTS_DIR / "svm_accuracy.txt", "w", encoding="utf-8") as f:
        f.write(f"SVM (LinearSVC) accuracy: {acc:.4f}\n")


def run_mlp(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    preprocessor = build_preprocessor_step2()
    features = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
    X_train = train_df[features]
    # Encode labels as integers to avoid dtype issues in early_stopping scoring
    le = LabelEncoder()
    y_train = le.fit_transform(train_df[TARGET_COLUMN].values)
    X_test = test_df[features]
    y_test = le.transform(test_df[TARGET_COLUMN].values)

    mlp = MLPClassifier(
        hidden_layer_sizes=(64,),
        activation="relu",
        solver="adam",
        max_iter=200,
        early_stopping=True,
        random_state=42,
    )
    pipe = Pipeline(steps=[("prep", preprocessor), ("clf", mlp)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    with open(REPORTS_DIR / "mlp_accuracy.txt", "w", encoding="utf-8") as f:
        f.write(f"MLP accuracy: {acc:.4f}\n")


def run_all(step: Optional[int] = None) -> None:
    train_df, test_df = load_adult_dataset()

    if step in (None, 1):
        run_step1(train_df, test_df)

    if step in (None, 2):
        run_kmeans(train_df)
        run_knn_last10(train_df, test_df)
        run_svm(train_df, test_df)
        run_mlp(train_df, test_df)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adult dataset practice project pipeline")
    parser.add_argument("--step", type=int, choices=[1, 2], default=None, help="Run only a specific step (1 or 2)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_all(step=args.step)


