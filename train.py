import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a fraud detection model.")
    parser.add_argument("--data_path", type=str, required=True, help="Path to creditcard.csv")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Directory to save artifacts")
    parser.add_argument(
        "--threshold_strategy",
        type=str,
        default="cost",
        choices=["cost", "f1"],
        help="How to choose the decision threshold on the validation set",
    )
    parser.add_argument("--fp_cost", type=float, default=10.0, help="Business cost of a false positive")
    parser.add_argument("--fn_cost", type=float, default=500.0, help="Business cost of a false negative")
    parser.add_argument("--use_smote", action="store_true", help="Add an XGBoost+SMOTE candidate model")
    return parser.parse_args()


def load_data(data_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(data_path)
    if "Class" not in df.columns:
        raise ValueError("Expected a 'Class' target column in the dataset.")

    X = df.drop(columns=["Class"])
    y = df["Class"]
    return X, y


def stratified_split(
    X: pd.DataFrame, y: pd.Series
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_models(y_train: pd.Series, use_smote: bool) -> Dict[str, object]:
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    logistic_model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    xgb_weighted = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=1,
        subsample=0.80,
        colsample_bytree=0.80,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1,
    )

    models: Dict[str, object] = {
        "logistic_regression_balanced": logistic_model,
        "xgboost_weighted": xgb_weighted,
    }

    if use_smote:
        xgb_smote = ImbPipeline(
            steps=[
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        max_depth=4,
                        min_child_weight=1,
                        subsample=0.80,
                        colsample_bytree=0.80,
                        reg_lambda=1.0,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        tree_method="hist",
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        models["xgboost_smote"] = xgb_smote

    return models


def compute_threshold_metrics(
    y_true: pd.Series,
    y_scores: np.ndarray,
    fp_cost: float,
    fn_cost: float,
) -> pd.DataFrame:
    thresholds = np.linspace(0.01, 0.99, 99)
    rows = []

    for threshold in thresholds:
        y_pred = (y_scores >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        cost = (fp * fp_cost) + (fn * fn_cost)

        rows.append(
            {
                "threshold": round(float(threshold), 4),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "business_cost": float(cost),
            }
        )

    return pd.DataFrame(rows)


def choose_threshold(metrics_df: pd.DataFrame, strategy: str) -> float:
    if strategy == "f1":
        best_row = metrics_df.sort_values(["f1", "precision", "recall"], ascending=[False, False, False]).iloc[0]
    else:
        best_row = metrics_df.sort_values(["business_cost", "fn", "fp"], ascending=[True, True, True]).iloc[0]
    return float(best_row["threshold"])


def evaluate_predictions(y_true: pd.Series, y_scores: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_scores)),
        "roc_auc": float(roc_auc_score(y_true, y_scores)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return metrics


def plot_precision_recall_curve(y_true: pd.Series, y_scores: np.ndarray, output_path: Path) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    ap = average_precision_score(y_true, y_scores)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f"PR curve (AP = {ap:.4f})", linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_confusion_matrix(y_true: pd.Series, y_scores: np.ndarray, threshold: float, output_path: Path) -> None:
    y_pred = (y_scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"Confusion Matrix @ threshold={threshold:.2f}")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_data(args.data_path)
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(X, y)

    models = build_models(y_train, use_smote=args.use_smote)

    summary_rows = []
    best_choice = None

    for model_name, model in models.items():
        print(f"Training {model_name}...")
        model.fit(X_train, y_train)

        val_scores = model.predict_proba(X_val)[:, 1]
        threshold_df = compute_threshold_metrics(
            y_true=y_val,
            y_scores=val_scores,
            fp_cost=args.fp_cost,
            fn_cost=args.fn_cost,
        )
        threshold_path = output_dir / f"threshold_metrics_{model_name}.csv"
        threshold_df.to_csv(threshold_path, index=False)

        chosen_threshold = choose_threshold(threshold_df, strategy=args.threshold_strategy)
        val_metrics = evaluate_predictions(y_val, val_scores, chosen_threshold)

        test_scores = model.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_predictions(y_test, test_scores, chosen_threshold)
        test_metrics["business_cost"] = float(
            (test_metrics["fp"] * args.fp_cost) + (test_metrics["fn"] * args.fn_cost)
        )

        summary_rows.append(
            {
                "model": model_name,
                "selected_threshold": chosen_threshold,
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
                "val_pr_auc": val_metrics["pr_auc"],
                "val_roc_auc": val_metrics["roc_auc"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_pr_auc": test_metrics["pr_auc"],
                "test_roc_auc": test_metrics["roc_auc"],
                "test_fp": test_metrics["fp"],
                "test_fn": test_metrics["fn"],
                "test_tp": test_metrics["tp"],
                "test_tn": test_metrics["tn"],
                "test_business_cost": test_metrics["business_cost"],
            }
        )

        if best_choice is None:
            best_choice = {
                "model_name": model_name,
                "model": model,
                "threshold": chosen_threshold,
                "test_scores": test_scores,
                "test_metrics": test_metrics,
            }
        else:
            if args.threshold_strategy == "f1":
                if test_metrics["f1"] > best_choice["test_metrics"]["f1"]:
                    best_choice = {
                        "model_name": model_name,
                        "model": model,
                        "threshold": chosen_threshold,
                        "test_scores": test_scores,
                        "test_metrics": test_metrics,
                    }
            else:
                if test_metrics["business_cost"] < best_choice["test_metrics"].get("business_cost", np.inf):
                    best_choice = {
                        "model_name": model_name,
                        "model": model,
                        "threshold": chosen_threshold,
                        "test_scores": test_scores,
                        "test_metrics": test_metrics,
                    }

    summary_df = pd.DataFrame(summary_rows).sort_values(
        by="test_business_cost" if args.threshold_strategy == "cost" else "test_f1",
        ascending=args.threshold_strategy == "cost",
    )
    summary_df.to_csv(output_dir / "metrics_summary.csv", index=False)

    if best_choice is None:
        raise RuntimeError("No models were trained.")

    plot_precision_recall_curve(
        y_true=y_test,
        y_scores=best_choice["test_scores"],
        output_path=output_dir / "precision_recall_curve.png",
    )
    plot_confusion_matrix(
        y_true=y_test,
        y_scores=best_choice["test_scores"],
        threshold=best_choice["threshold"],
        output_path=output_dir / "confusion_matrix.png",
    )

    joblib.dump(best_choice["model"], output_dir / "best_model.joblib")

    results_payload = {
        "selected_model": best_choice["model_name"],
        "threshold_strategy": args.threshold_strategy,
        "fp_cost": args.fp_cost,
        "fn_cost": args.fn_cost,
        "selected_threshold": best_choice["threshold"],
        "test_metrics": best_choice["test_metrics"],
    }

    with open(output_dir / "best_model_results.json", "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    print("Training complete.")
    print(summary_df.to_string(index=False))
    print(f"Best model: {best_choice['model_name']}")
    print(f"Artifacts saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
