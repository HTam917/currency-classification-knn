from pathlib import Path
import urllib.request

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt"
DATA_PATH = Path("data/banknote_authentication.csv")
MODEL_PATH = Path("models/knn_pipeline.joblib")
OUT_DIR = Path("outputs")
FEATURES = ["variance", "skewness", "curtosis", "entropy"]
TARGET = "class"
K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21, 31]


def load_data() -> pd.DataFrame:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        raw_path = DATA_PATH.with_suffix(".txt")
        urllib.request.urlretrieve(DATA_URL, raw_path)
        df = pd.read_csv(raw_path, header=None, names=FEATURES + [TARGET])
        df.to_csv(DATA_PATH, index=False)
        raw_path.unlink(missing_ok=True)
    return pd.read_csv(DATA_PATH)


def eval_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def run_eda(df: pd.DataFrame) -> None:
    counts = df[TARGET].value_counts().sort_index()
    total = len(df)
    summary = df.describe().T.round(4)
    summary["missing"] = df.isnull().sum()
    summary["note"] = ""
    summary.loc[TARGET, "note"] = (
        f"Class 0: {counts[0]} ({counts[0]/total:.2%}); "
        f"Class 1: {counts[1]} ({counts[1]/total:.2%})"
    )
    summary.index.name = "feature"
    summary.to_csv(OUT_DIR / "eda_summary.csv")

    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1], hspace=0.38, wspace=0.3)
    for i, col in enumerate(FEATURES):
        ax = fig.add_subplot(gs[0, i])
        sns.histplot(data=df, x=col, hue=TARGET, kde=True, ax=ax, palette="Set1", legend=(i == 3))
        ax.set_title(col)
        ax.set_xlabel("")
    ax_box = fig.add_subplot(gs[1, :])
    sns.boxplot(data=df[FEATURES], ax=ax_box, palette="pastel")
    ax_box.set_title("So sánh phân bố và thang đo của 4 đặc trưng Wavelet (trước chuẩn hóa)")
    ax_box.set_ylabel("Giá trị")
    ax_box.grid(axis="y", linestyle="--", alpha=0.5)
    fig.savefig(OUT_DIR / "feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Ma trận tương quan giữa các đặc trưng và nhãn lớp")
    fig.savefig(OUT_DIR / "correlation_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cm(y_true, y_pred, title: str, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=["Lớp 0", "Lớp 1"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_manual_knn_example(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    idx_c0 = y_train[y_train == 0].index[:3]
    idx_c1 = y_train[y_train == 1].index[:2]
    train_subset = X_train.loc[list(idx_c0) + list(idx_c1)].copy()
    train_labels = y_train.loc[train_subset.index]

    query_idx = X_test.index[0]
    query_vec = X_test.loc[query_idx].values.astype(float)
    query_true = int(y_test.loc[query_idx])

    dists = np.sqrt(((train_subset.values - query_vec) ** 2).sum(axis=1))
    tbl = train_subset.round(4).copy()
    tbl.insert(0, "sample_id", [f"Train #{idx}" for idx in tbl.index])
    tbl["class"] = train_labels.values
    tbl["euclidean_distance"] = np.round(dists, 4)
    tbl = tbl.sort_values("euclidean_distance", ascending=True).reset_index(drop=True)
    tbl["rank"] = np.arange(1, len(tbl) + 1)
    tbl["in_top3"] = np.where(tbl["rank"] <= 3, "Có", "Không")

    top3_votes = tbl.loc[tbl["rank"] <= 3, "class"].value_counts()
    pred_class = int(top3_votes.idxmax())
    tbl["k3_vote_result"] = f"Dự đoán: Lớp {pred_class} (thực tế: Lớp {query_true})"

    query_row = pd.DataFrame([{
        "sample_id": f"Mẫu mới (Test #{query_idx})",
        **{f: round(float(X_test.loc[query_idx, f]), 4) for f in FEATURES},
        "class": query_true,
        "euclidean_distance": 0.0,
        "rank": 0,
        "in_top3": "Query",
        "k3_vote_result": f"Bỏ phiếu k=3 -> Lớp {pred_class}",
    }])
    pd.concat([query_row, tbl], ignore_index=True).to_csv(OUT_DIR / "manual_knn_example.csv", index=False)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = load_data()
    assert len(df) == 1372, f"Expected 1372 rows, got {len(df)}"
    assert int(df.isnull().sum().sum()) == 0, "Dataset contains missing values"

    run_eda(df)

    X = df[FEATURES]
    y = df[TARGET]
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, random_state=42, stratify=y_trainval
    )

    idx_tr, idx_va, idx_te = set(X_train.index), set(X_val.index), set(X_test.index)
    assert idx_tr.isdisjoint(idx_va) and idx_tr.isdisjoint(idx_te) and idx_va.isdisjoint(idx_te), "Data split overlap"
    assert len(idx_tr) + len(idx_va) + len(idx_te) == len(df), "Split sizes do not sum to dataset size"

    tuning_rows = []
    for k in K_VALUES:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=k, metric="euclidean")),
        ])
        pipe.fit(X_train, y_train)
        m = eval_metrics(y_val, pipe.predict(X_val))
        tuning_rows.append({"k": k, **m})

    tuning_df = pd.DataFrame(tuning_rows)
    tuning_df.to_csv(OUT_DIR / "k_tuning.csv", index=False)

    best_row = max(tuning_rows, key=lambda r: (r["f1"], r["accuracy"]))
    best_k = int(best_row["k"])

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(tuning_df["k"], tuning_df["accuracy"], marker="o", label="Accuracy (Val)")
    ax.plot(tuning_df["k"], tuning_df["f1"], marker="s", linestyle="--", label="F1-score (Val)")
    ax.axvline(best_k, color="red", linestyle=":", label=f"Best k = {best_k}")
    ax.set_xticks(K_VALUES)
    ax.set_xlabel("Giá trị k")
    ax.set_ylabel("Điểm số")
    ax.set_title("Khảo sát siêu tham số k của KNN trên tập Validation")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.savefig(OUT_DIR / "k_tuning.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    best_knn = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=best_k, metric="euclidean")),
    ])
    best_knn.fit(X_trainval, y_trainval)
    knn_pred = best_knn.predict(X_test)

    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_trainval, y_trainval)
    dt_pred = dt.predict(X_test)

    comp_df = pd.DataFrame([
        {"model": f"KNN (k={best_k}, StandardScaler)", **eval_metrics(y_test, knn_pred)},
        {"model": "Decision Tree (random_state=42)", **eval_metrics(y_test, dt_pred)},
    ])
    comp_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)

    plot_cm(y_test, knn_pred, f"Confusion Matrix - KNN (k={best_k})", OUT_DIR / "cm_knn.png")
    plot_cm(y_test, dt_pred, "Confusion Matrix - Decision Tree", OUT_DIR / "cm_decision_tree.png")

    joblib.dump(best_knn, MODEL_PATH)
    loaded_knn = joblib.load(MODEL_PATH)
    assert np.array_equal(loaded_knn.predict(X_test), knn_pred), "Loaded model predictions mismatch"
    assert np.allclose(loaded_knn.predict_proba(X_test), best_knn.predict_proba(X_test)), "Loaded model probabilities mismatch"

    build_manual_knn_example(X_train, y_train, X_test, y_test)

    print(f"Done! Split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    print(f"Best k={best_k} (Val F1={best_row['f1']}, Acc={best_row['accuracy']})")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
