"""Single-image prediction CLI with side-by-side OpenCV feature visualization."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np

from src.config import ARTIFACTS_DIR, BEST_MODEL_PATH
from src.features import get_extractor, load_image_bgr, visualize_feature_steps


def load_model_bundle(model_path: Path = BEST_MODEL_PATH) -> dict[str, Any]:
    """Load the saved scikit-learn pipeline bundle."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {model_path}. Run `python -m src.train` first."
        )
    return joblib.load(model_path)


def predict_bgr_image(
    image_bgr: np.ndarray, bundle: dict[str, Any]
) -> tuple[str, dict[str, float]]:
    """Run feature extraction and classification on a single BGR image."""
    extractor = get_extractor(bundle["feature_mode"])
    features = extractor(image_bgr).reshape(1, -1)
    pipeline = bundle["pipeline"]
    classes = list(bundle["classes"])

    pred_idx = int(pipeline.predict(features)[0])
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(features)[0]
    else:
        probs = np.zeros(len(classes), dtype=np.float32)
        probs[pred_idx] = 1.0

    prob_map = {cls: float(prob) for cls, prob in zip(classes, probs)}
    return classes[pred_idx], prob_map


def render_prediction_figure(
    image_bgr: np.ndarray,
    pred_label: str,
    prob_map: dict[str, float],
    output_path: Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot intermediate OpenCV steps alongside predicted class probabilities."""
    steps = visualize_feature_steps(image_bgr)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.8))

    panels = [
        ("Input (128x128)", steps["original"], None),
        ("Canny Edges", steps["edges"], "gray"),
        ("Gradient Magnitude (HOG)", steps["gradients"], "gray"),
        ("Foreground Mask", steps["mask"], "gray"),
        ("Contour + Hull + Defects", steps["contour_hull"], None),
    ]

    for ax, (title, img, cmap) in zip(axes.ravel()[:5], panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    prob_ax = axes.ravel()[5]
    labels = list(prob_map.keys())
    values = [prob_map[k] * 100.0 for k in labels]
    colors = ["#2b8a3e" if lbl == pred_label else "#868e96" for lbl in labels]
    y_pos = np.arange(len(labels))
    prob_ax.barh(y_pos, values, color=colors)
    prob_ax.set_yticks(y_pos)
    prob_ax.set_yticklabels(labels)
    prob_ax.set_xlim(0, 105)
    prob_ax.set_xlabel("Confidence (%)")
    prob_ax.set_title(f"Prediction: {pred_label.upper()}", fontsize=11, fontweight="bold")
    for idx, val in enumerate(values):
        prob_ax.text(val + 1.5, idx, f"{val:.1f}%", va="center", fontsize=9)

    fig.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict Rock/Paper/Scissors for an image and visualize OpenCV steps."
    )
    parser.add_argument("--image", type=Path, required=True, help="Path to input image.")
    parser.add_argument(
        "--model",
        type=Path,
        default=BEST_MODEL_PATH,
        help="Path to saved joblib model bundle.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ARTIFACTS_DIR / "prediction_preview.png",
        help="Where to save the side-by-side prediction visual.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save the figure without opening a GUI window.",
    )
    args = parser.parse_args()

    bundle = load_model_bundle(args.model)
    image_bgr = load_image_bgr(args.image)
    pred_label, prob_map = predict_bgr_image(image_bgr, bundle)

    print(
        f"Model: {bundle['feature_mode']} + {bundle['classifier_name']}\n"
        f"Predicted class: {pred_label}"
    )
    for cls, prob in prob_map.items():
        print(f"  {cls:10s}: {prob * 100:5.1f}%")

    render_prediction_figure(
        image_bgr,
        pred_label,
        prob_map,
        output_path=args.output,
        show=not args.no_show,
    )
    print(f"Saved prediction visualization to {args.output}")


if __name__ == "__main__":
    main()
