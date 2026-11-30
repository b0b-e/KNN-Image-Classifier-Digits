import sys
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.datasets import load_digits
    from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
    from sklearn.model_selection import train_test_split
except ImportError as exc:
    print(
        "A required package is missing. Create and activate a virtual environment, "
        "then run: python -m pip install -r requirements.txt"
    )
    print(f"Missing package details: {exc}")
    sys.exit(1)


RANDOM_STATE = 42
K = 3
TEST_SIZE = 0.20
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"


def euclidean_distance(a, b):
    """Return the Euclidean distance between two feature vectors."""
    difference = a - b
    return np.sqrt(np.dot(difference, difference))


def predict_one(x, X_train, y_train, k):
    """Predict one test sample using the manually implemented KNN algorithm."""
    if k < 1 or k > len(X_train):
        raise ValueError("K must be at least 1 and no larger than the training set.")

    distances = np.sqrt(np.sum((X_train - x) ** 2, axis=1))
    nearest_indices = np.argpartition(distances, kth=k - 1)[:k]
    nearest_labels = y_train[nearest_indices]

    # np.bincount counts each digit vote; argmax selects the smallest digit
    # when two or more digits receive the same highest vote count.
    vote_counts = np.bincount(nearest_labels, minlength=10)
    return int(np.argmax(vote_counts))


def predict(X_test, X_train, y_train, k):
    """Predict labels for every test sample."""
    return np.array(
        [predict_one(test_sample, X_train, y_train, k) for test_sample in X_test],
        dtype=int,
    )


def save_dataset_samples(images, labels, class_names):
    """Save a grid of ten example digit images."""
    figure, axes = plt.subplots(2, 5, figsize=(10, 4.5))
    axes = axes.ravel()

    for index in range(10):
        image_index = np.flatnonzero(labels == class_names[index])[0]
        axes[index].imshow(images[image_index], cmap="gray")
        axes[index].set_title(f"Digit {class_names[index]}")
        axes[index].axis("off")

    figure.suptitle("Examples from the Digits Dataset", fontsize=14)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "dataset_samples.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_confusion_matrix(actual, predicted, class_names):
    """Save the confusion matrix with digit labels on both axes."""
    figure, axis = plt.subplots(figsize=(8, 7))
    display = ConfusionMatrixDisplay.from_predictions(
        actual,
        predicted,
        labels=class_names,
        cmap="Blues",
        ax=axis,
        colorbar=True,
    )
    axis.set_title("KNN Confusion Matrix")
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("Actual label")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_prediction_samples(images, actual, predicted):
    """Save a readable grid mixing correct and incorrect test predictions."""
    correct_indices = np.flatnonzero(actual == predicted)
    incorrect_indices = np.flatnonzero(actual != predicted)

    selected = []
    selected.extend(correct_indices[:6].tolist())
    selected.extend(incorrect_indices[:6].tolist())

    # Fill remaining spaces with other test examples if fewer than six errors exist.
    if len(selected) < 12:
        remaining = [index for index in range(len(actual)) if index not in selected]
        selected.extend(remaining[:12 - len(selected)])

    figure, axes = plt.subplots(4, 3, figsize=(10, 9))
    axes = axes.ravel()

    for plot_index, test_index in enumerate(selected):
        axes[plot_index].imshow(images[test_index], cmap="gray")
        is_correct = actual[test_index] == predicted[test_index]
        status = "Correct" if is_correct else "Incorrect"
        axes[plot_index].set_title(
            f"Actual: {actual[test_index]}\n"
            f"Predicted: {predicted[test_index]} ({status})",
            fontsize=10,
        )
        axes[plot_index].axis("off")

    for unused_axis in axes[len(selected):]:
        unused_axis.axis("off")

    figure.suptitle("Test Predictions: Actual vs Predicted", fontsize=14)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(OUTPUT_DIR / "predictions.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    digits = load_digits()
    images = digits.images
    feature_data = digits.data
    labels = digits.target
    class_names = np.array(digits.target_names, dtype=int)
    image_height, image_width = images.shape[1:]

    print("Dataset: scikit-learn load_digits")
    print(f"Number of samples: {len(labels)}")
    print(f"Image dimensions: {image_height} x {image_width}")
    print(f"Number of classes: {len(class_names)}")
    print(f"Available digit labels: {class_names.tolist()}")
    print()

    save_dataset_samples(images, labels, class_names)
    print(f"Saved dataset samples: {OUTPUT_DIR / 'dataset_samples.png'}")

    flattened_features = feature_data.reshape(len(images), -1)
    normalized_features = flattened_features / 16.0
    print(
        f"Feature shape: {flattened_features.shape}; "
        f"each image has {flattened_features.shape[1]} features"
    )
    print(
        f"Normalized pixel range: {normalized_features.min():.2f} to "
        f"{normalized_features.max():.2f}"
    )

    X_train, X_test, y_train, y_test, images_train, images_test = train_test_split(
        normalized_features,
        labels,
        images,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"K value: {K}")
    print("Running manual NumPy KNN...")

    predictions = predict(X_test, X_train, y_train, K)
    accuracy = accuracy_score(y_test, predictions)

    print(f"\nTest accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=class_names,
            target_names=[str(digit) for digit in class_names],
            digits=4,
        )
    )

    save_confusion_matrix(y_test, predictions, class_names)
    save_prediction_samples(images_test, y_test, predictions)

    print("\nGenerated output files:")
    print(f"- {OUTPUT_DIR / 'dataset_samples.png'}")
    print(f"- {OUTPUT_DIR / 'confusion_matrix.png'}")
    print(f"- {OUTPUT_DIR / 'predictions.png'}")
    print("\nProject completed successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Execution failed: {exc}", file=sys.stderr)
        sys.exit(1)
