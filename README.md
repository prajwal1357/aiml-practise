# Vision & ML Fundamentals Lab (Rock-Paper-Scissors)

A hands-on, code-first project for Python developers learning how **computer vision** and **classical machine learning** work together—using **OpenCV** to turn images into meaningful numbers and **scikit-learn** to train, compare, and diagnose classifiers.

## What You Will Learn

1. **Images as Data**: Loading a balanced ~300-image dataset (`rock`, `paper`, `scissors`) and preventing data leakage with a deterministic stratified split.
2. **Feature Engineering with OpenCV**: Comparing flattened raw pixels (`32x32` = 1,024 values) against engineered OpenCV descriptors:
   - **HOG (Histogram of Oriented Gradients)** for hand edge orientation
   - **Contour & Convex-Hull Geometry** (area ratio, aspect ratio, solidity, convexity defects, Hu moments)
   - **Compact HSV Color Histograms**
3. **Training & Diagnosing Models**: Comparing `LogisticRegression`, `SVC (RBF)`, and `RandomForestClassifier` inside `StandardScaler` pipelines, reading learning curves, confusion matrices, and misclassified examples.
4. **Inference & Domain Shift**: Testing new images via CLI or an optional live OpenCV webcam feed.

## Quick Start

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download and sample 300 images (100 per class)
python -m src.download_data

# 4. Run the comparison lab (saves best_model.joblib + diagnostic plots)
python -m src.train

# 5. Predict on a single image
python -m src.predict --image data\rps\paper\paper_000.png

# 6. Optional: live webcam test
python -m src.predict_webcam
```

## Interactive Notebook

Open `notebooks/01_vision_ml_walkthrough.ipynb` in Jupyter (`jupyter notebook`) or VS Code to walk through every transformation, experiment, and plot step-by-step.
