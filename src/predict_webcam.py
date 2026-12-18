"""Optional live OpenCV webcam tester for the trained Rock-Paper-Scissors model."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from src.config import BEST_MODEL_PATH
from src.features import visualize_feature_steps
from src.predict import load_model_bundle, predict_bgr_image


def run_webcam(model_path: Path = BEST_MODEL_PATH, camera_index: int = 0) -> None:
    """Capture frames from webcam, classify centered ROI, and overlay contours."""
    bundle = load_model_bundle(model_path)
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam index {camera_index}. Check camera permissions."
        )

    history: deque[dict[str, float]] = deque(maxlen=8)
    print("Webcam started. Place your hand inside the box against a plain background.")
    print("Press 'q' or ESC to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            box_size = min(h, w) // 2
            x1 = (w - box_size) // 2
            y1 = (h - box_size) // 2
            x2 = x1 + box_size
            y2 = y1 + box_size

            roi = frame[y1:y2, x1:x2]
            _, prob_map = predict_bgr_image(roi, bundle)
            history.append(prob_map)

            avg_probs = {
                cls: float(np.mean([item[cls] for item in history]))
                for cls in bundle["classes"]
            }
            pred_label = max(avg_probs, key=avg_probs.get)
            confidence = avg_probs[pred_label] * 100.0

            steps = visualize_feature_steps(roi)
            contour_preview = cv2.cvtColor(steps["contour_hull"], cv2.COLOR_RGB2BGR)
            contour_preview = cv2.resize(contour_preview, (160, 160))
            frame[12:172, w - 172 : w - 12] = contour_preview

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 100), 2)
            cv2.putText(
                frame,
                f"{pred_label.upper()} ({confidence:.1f}%)",
                (x1, max(30, y1 - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 220, 100),
                2,
            )

            for idx, cls in enumerate(bundle["classes"]):
                bar_y = 32 + idx * 28
                prob = avg_probs[cls]
                cv2.putText(
                    frame,
                    f"{cls:8s} {prob * 100:4.0f}%",
                    (16, bar_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )
                cv2.rectangle(
                    frame,
                    (150, bar_y - 14),
                    (150 + int(prob * 140), bar_y - 2),
                    (0, 200, 100) if cls == pred_label else (160, 160, 160),
                    -1,
                )

            cv2.imshow("RPS Vision & ML Lab (press q to quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live webcam predictor for RPS model.")
    parser.add_argument(
        "--model",
        type=Path,
        default=BEST_MODEL_PATH,
        help="Path to saved model bundle.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    args = parser.parse_args()
    run_webcam(model_path=args.model, camera_index=args.camera)


if __name__ == "__main__":
    main()
