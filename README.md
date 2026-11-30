# Handwritten Digit Recognition Using KNN

This project predicts which handwritten digit (0–9) appears in an 8 × 8 grayscale image. It uses a manual K-Nearest Neighbors implementation written with NumPy; Scikit-learn is used only for loading the dataset, splitting data, and calculating evaluation metrics.

## Project overview

The program loads the built-in `load_digits()` dataset, preprocesses the images, splits the data, predicts held-out test images using manual KNN, and saves visual results. It is designed to demonstrate supervised image classification in a small, understandable Python project.

## Problem statement and real-life applications

A handwritten digit recognition system identifies digits in images. Similar technology can assist with postal processing, digitizing handwritten forms, and reading records. This educational implementation is not a production-ready handwriting service.

## KNN algorithm explained

KNN is a supervised learning algorithm. It stores labelled training examples and compares a new image with them. `K` is the number of nearest examples used for the prediction.

1. Flatten and normalize the new image.
2. Calculate Euclidean distance from every training image.
3. Select the K smallest distances.
4. Count the training labels among those neighbors.
5. Choose the digit with the most votes.

Euclidean distance is:

`d(a, b) = sqrt(sum((a[i] - b[i])^2))`

Here, `a` and `b` are 64-value pixel vectors. Conceptually, two similar handwritten images produce a small distance. For example, with K = 3, if the closest three training digits are 7, 7, and 1, the algorithm predicts 7.

For tied votes, `np.argmax(np.bincount(nearest_labels))` chooses the smallest digit label. With the current values, the implementation does not normally encounter a tie.

## Dataset description

The project uses Scikit-learn's built-in `load_digits()` dataset. It contains 8 × 8 grayscale images, 64 numeric pixel values per image, ten digit classes (0–9), and pixel intensities from 0–16.

The exact sample count and class distribution are printed by `main.py`; they are not hardcoded.

## Preprocessing and data splitting

Each 8 × 8 image is flattened into a 64-value NumPy feature vector. Pixel values are divided by 16.0 so they range from 0–1.

The data is split with 80% for training and 20% for testing. `random_state=42` makes the split repeatable, and `stratify=labels` keeps the digit distribution balanced in both sets.

## Implementation walkthrough

The execution flow is in `main.py`:

- `euclidean_distance(a, b)` calculates distance between two vectors.
- `predict_one(x, X_train, y_train, k)` calculates every distance, selects nearest neighbors with `np.argpartition`, and performs majority voting.
- `predict(X_test, X_train, y_train, k)` calls `predict_one` for the complete test set.
- `save_dataset_samples`, `save_confusion_matrix`, and `save_prediction_samples` generate the visualizations.
- Scikit-learn's `accuracy_score`, `classification_report`, and confusion-matrix display calculate and present evaluation results.

No `KNeighborsClassifier` or other library-provided KNN implementation is used.

## Project structure

```text
KNN-Handwritten-Digit-Recognition/
├── main.py
├── requirements.txt
├── README.md
├── VIDEO_DEMONSTRATION_GUIDE.md
├── .gitignore
└── outputs/
    ├── dataset_samples.png
    ├── confusion_matrix.png
    └── predictions.png
```

## Installation and operation

Open a terminal in this project directory.

### Windows PowerShell

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
python main.py
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python3 main.py
```

The program prints the dataset summary, split counts, selected K value, test accuracy, and classification report. It then saves three figures without requiring a graphical display.

## Actual completed test run

- **K value:** 3
- **Actual test accuracy:** 98.61% (0.9861)
- **Dataset:** 1797 samples
- **Training/testing split:** 1437 training samples and 360 testing samples
- **Random seed:** 42
- **Test split:** 20% with stratification

## Expected results

A normal run prints the number of samples, 8 × 8 image dimensions, ten classes, 80/20 split counts, and measured accuracy. It also prints precision, recall, and F1-score for digits 0–9.

The run generates:

- `outputs/dataset_samples.png`
- `outputs/confusion_matrix.png`
- `outputs/predictions.png`

These outputs should be reproducible because the split and algorithm inputs are fixed.

## Limitations

- Prediction becomes slower as the number of training samples grows.
- Results depend on K and the selected distance measure.
- Flattening loses some spatial interpretation.
- Handwriting styles and image quality affect accuracy.
- This educational project is not suitable for a production handwriting service.

## Conclusion

The project demonstrates the complete KNN workflow: numerical image preparation, manual Euclidean-distance neighbor selection, majority voting, held-out testing, and visualization-based evaluation.
