"""Training and comparison lab: raw pixels vs. OpenCV features across classifiers."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import ARTIFACTS_DIR, BEST_MODEL_PATH, CLASSES, RANDOM_SEED
from src.download_data import load_dataset_splits
from src.features import FeatureMode, build_feature_matrix, load_image_bgr


@dataclass
class ExperimentResult:
    feature_mode: FeatureMode
    classifier_name: str
    train_accuracy: float
    test_accuracy: float
    fit_seconds: float
    pipeline: Pipeline
    y_test_pred: np.ndarray


def get_candidate_classifiers() -> dict[str, Any]:
    """Return classical scikit-learn classifiers to compare."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_SEED
        ),
        "SVC_RBF": SVC(
            kernel="rbf", C=3.0, probability=True, random_state=RANDOM_SEED
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_SEED
        ),
    }


def _plot_comparison_bar(results: list[ExperimentResult], output_path: Path) -> None:
    clf_names = list(dict.fromkeys(r.classifier_name for r in results))
    lookup = {(r.feature_mode, r.classifier_name): r.test_accuracy for r in results}

    raw_scores = [lookup[("raw_pixels", c)] * 100.0 for c in clf_names]
    cv_scores = [lookup[("opencv_features", c)] * 100.0 for c in clf_names]

    x = np.arange(len(clf_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars_raw = ax.bar(x - width / 2, raw_scores, width, label="Raw Pixels (32x32)")
    bars_cv = ax.bar(
        x + width / 2, cv_scores, width, label="OpenCV Features (HOG + Shape + HSV)"
    )

    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Raw Pixels vs. OpenCV Engineered Features")
    ax.set_xticks(x)
    ax.set_xticklabels(clf_names)
    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (bars_raw, bars_cv):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_learning_curve(
    pipeline: Pipeline,
    x_train: np.ndarray,
    y_train: np.ndarray,
    title: str,
    output_path: Path,
) -> None:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    train_sizes, train_scores, val_scores = learning_curve(
        clone(pipeline),
        x_train,
        y_train,
        cv=cv,
        train_sizes=np.linspace(0.2, 1.0, 5),
        scoring="accuracy",
        n_jobs=1,
    )

    train_mean = train_scores.mean(axis=1) * 100.0
    train_std = train_scores.std(axis=1) * 100.0
    val_mean = val_scores.mean(axis=1) * 100.0
    val_std = val_scores.std(axis=1) * 100.0

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(train_sizes, train_mean, "o-", label="Training Accuracy")
    ax.fill_between(
        train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15
    )
    ax.plot(train_sizes, val_mean, "s-", label="5-Fold CV Accuracy")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15)

    ax.set_xlabel("Number of Training Images")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"Learning Curve: {title}")
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=list(CLASSES),
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )
    ax.set_title(f"Confusion Matrix: {title}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_misclassified_gallery(
    test_paths: list[Path],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray | None,
    output_path: Path,
    max_items: int = 12,
) -> int:
    wrong_indices = [i for i in range(len(y_true)) if y_true[i] != y_pred[i]]
    if not wrong_indices:
        fig, ax = plt.subplots(figsize=(6, 2.5))
        ax.text(
            0.5,
            0.5,
            "0 misclassified test images (100% test accuracy)!",
            ha="center",
            va="center",
            fontsize=12,
        )
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return 0

    shown = wrong_indices[:max_items]
    cols = min(4, len(shown))
    rows = int(np.ceil(len(shown) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax_idx, ax in enumerate(axes_flat):
        if ax_idx >= len(shown):
            ax.axis("off")
            continue
        sample_idx = shown[ax_idx]
        bgr = load_image_bgr(test_paths[sample_idx])
        rgb = bgr[:, :, ::-1]
        true_lbl = CLASSES[int(y_true[sample_idx])]
        pred_lbl = CLASSES[int(y_pred[sample_idx])]
        conf_str = (
            f" ({y_probs[sample_idx][int(y_pred[sample_idx])] * 100:.0f}%)"
            if y_probs is not None
            else ""
        )
        ax.imshow(rgb)
        ax.set_title(f"True: {true_lbl}\nPred: {pred_lbl}{conf_str}", fontsize=9)
        ax.axis("off")

    fig.suptitle("Misclassified Test Images", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return len(wrong_indices)


def run_training_lab() -> dict[str, Any]:
    """Run the full comparison lab, save evaluation plots, and export best model."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    train_paths, test_paths, y_train_list, y_test_list = load_dataset_splits()
    y_train = np.array(y_train_list, dtype=np.int64)
    y_test = np.array(y_test_list, dtype=np.int64)

    print(
        f"Loaded {len(train_paths)} train / {len(test_paths)} test images "
        f"across classes {list(CLASSES)}."
    )

    feature_modes: tuple[FeatureMode, ...] = ("raw_pixels", "opencv_features")
    feature_matrices: dict[FeatureMode, tuple[np.ndarray, np.ndarray]] = {}
    for mode in feature_modes:
        x_tr = build_feature_matrix(train_paths, mode)
        x_te = build_feature_matrix(test_paths, mode)
        feature_matrices[mode] = (x_tr, x_te)
        print(f"Extracted '{mode}' matrix: train={x_tr.shape}, test={x_te.shape}")

    results: list[ExperimentResult] = []
    candidates = get_candidate_classifiers()

    print("\n--- Model Comparison Results ---")
    for mode in feature_modes:
        x_tr, x_te = feature_matrices[mode]
        for clf_name, clf in candidates.items():
            pipeline = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", clone(clf)),
                ]
            )
            t0 = time.perf_counter()
            pipeline.fit(x_tr, y_train)
            fit_sec = time.perf_counter() - t0

            y_tr_pred = pipeline.predict(x_tr)
            y_te_pred = pipeline.predict(x_te)
            tr_acc = float(accuracy_score(y_train, y_tr_pred))
            te_acc = float(accuracy_score(y_test, y_te_pred))

            results.append(
                ExperimentResult(
                    feature_mode=mode,
                    classifier_name=clf_name,
                    train_accuracy=tr_acc,
                    test_accuracy=te_acc,
                    fit_seconds=fit_sec,
                    pipeline=pipeline,
                    y_test_pred=y_te_pred,
                )
            )
            print(
                f"{mode:16s} | {clf_name:18s} | "
                f"train={tr_acc * 100:5.1f}% | test={te_acc * 100:5.1f}% | {fit_sec:.2f}s"
            )

    best = max(
        results,
        key=lambda r: (
            r.test_accuracy,
            1 if r.feature_mode == "opencv_features" else 0,
            -r.fit_seconds,
        ),
    )
    print(
        f"\nBest pipeline: {best.feature_mode} + {best.classifier_name} "
        f"(test accuracy = {best.test_accuracy * 100:.1f}%)"
    )
    print("\nClassification Report (Best Pipeline):")
    print(
        classification_report(
            y_test, best.y_test_pred, target_names=list(CLASSES), digits=3
        )
    )

    x_best_train, x_best_test = feature_matrices[best.feature_mode]
    y_best_probs = (
        best.pipeline.predict_proba(x_best_test)
        if hasattr(best.pipeline, "predict_proba")
        else None
    )

    _plot_comparison_bar(results, ARTIFACTS_DIR / "comparison_bar.png")
    _plot_learning_curve(
        best.pipeline,
        x_best_train,
        y_train,
        f"{best.feature_mode} + {best.classifier_name}",
        ARTIFACTS_DIR / "learning_curves.png",
    )
    _plot_confusion_matrix(
        y_test,
        best.y_test_pred,
        f"{best.feature_mode} + {best.classifier_name}",
        ARTIFACTS_DIR / "confusion_matrix.png",
    )
    num_errors = _plot_misclassified_gallery(
        test_paths,
        y_test,
        best.y_test_pred,
        y_best_probs,
        ARTIFACTS_DIR / "misclassified_gallery.png",
    )

    bundle = {
        "pipeline": best.pipeline,
        "feature_mode": best.feature_mode,
        "classifier_name": best.classifier_name,
        "classes": CLASSES,
        "test_accuracy": best.test_accuracy,
    }
    joblib.dump(bundle, BEST_MODEL_PATH)
    print(f"Saved best model bundle to {BEST_MODEL_PATH}")
    print(f"Saved evaluation plots to {ARTIFACTS_DIR} (test errors: {num_errors})")

    return {
        "results": results,
        "best": best,
        "num_test_errors": num_errors,
        "artifacts_dir": ARTIFACTS_DIR,
        "model_path": BEST_MODEL_PATH,
    }


def main() -> None:
    run_training_lab()


if __name__ == "__main__":
    main()
