# Project Plan & Agent Build Brief
## Handwritten Digit Recognition Using K-Nearest Neighbors (KNN)

**Course:** Machine Learning  
**Assignment:** Assignment 3 — 8 Marks  
**Project type:** Supervised machine learning / image classification  
**Primary language:** Python  
**Demonstration length:** Approximately 5 minutes

---

## 1. Purpose of This Plan

This document is the complete build brief for a coding agent. The agent should use it to create, test, and document a small working Machine Learning project from scratch.

The project should demonstrate how the **K-Nearest Neighbors (KNN)** algorithm can classify handwritten digit images. It should be suitable for an undergraduate assignment and simple enough for the student to understand, operate, explain, and demonstrate.

**Important scope decision:** Implement the KNN classification logic manually using NumPy. Do not use Scikit-learn's prebuilt `KNeighborsClassifier`. Scikit-learn may be used for loading the dataset, splitting the data, and calculating evaluation metrics.

The priority is a correct, reproducible, beginner-friendly implementation—not a production-grade application.

## 2. Project Goal and Problem Statement

### Project title
**Handwritten Digit Recognition Using KNN**

### Problem statement
Build an image classification program that can recognize handwritten digits from 0 to 9. The program will use labelled examples of handwritten digits to predict the digit shown in an unseen image.

### Learning objectives
By completing this project, the student should be able to explain:

1. What supervised learning and image classification mean.
2. How an image is represented as numerical data.
3. Why an image is flattened into a feature vector before applying this version of KNN.
4. How Euclidean distance measures similarity between two images.
5. How K nearest neighbors are selected.
6. How majority voting produces a predicted class.
7. How a model is tested and evaluated using accuracy and a confusion matrix.

## 3. Scope and Design Decisions

Keep the project intentionally small.

| Item | Decision |
|---|---|
| Algorithm | K-Nearest Neighbors (KNN) |
| Learning type | Supervised learning |
| Application | Handwritten digit image classification |
| Dataset | Scikit-learn built-in `load_digits()` dataset |
| Image dimensions | 8 × 8 grayscale pixels |
| Number of classes | 10 digit classes: 0–9 |
| Main implementation | Python and NumPy |
| Visualization | Matplotlib |
| Data splitting and metrics | Scikit-learn utilities |
| Initial K value | K = 3; make it a clearly named, easily editable constant |
| Train/test split | 80% training, 20% testing |
| Reproducibility | Fixed random seed and stratified split |
| User interface | Command-line execution with plots; no web app or GUI |
| Launch command | `python main.py` |

### Why this dataset?

Use `sklearn.datasets.load_digits` because it is built into Scikit-learn, small, quick to load, and does not require downloading or manually organizing image files. Its images are 8 × 8 grayscale arrays with pixel intensities in the range 0–16. This makes it suitable for a compact academic demonstration.

Do not switch to MNIST or another external dataset unless the selected built-in dataset is genuinely unavailable. Avoid adding dataset download steps.

### Why KNN?

KNN is an intuitive supervised learning algorithm. To classify a new image, it compares that image with labelled training images, finds the K most similar examples, and predicts the label that appears most often among those neighbors.

---

## 4. Required Technology and Dependencies

Use only the following libraries unless a genuine technical reason requires something else:

- **Python 3:** Main programming language.
- **NumPy:** Array handling, feature preparation, distance calculations, sorting/selection, and majority voting.
- **Matplotlib:** Display and save dataset samples, the confusion matrix, and predictions.
- **Scikit-learn:** Load the built-in dataset, split the data, and calculate evaluation metrics.

Do not use TensorFlow, PyTorch, Keras, OpenCV, a hosted API, or any deep learning framework. Do not require a GPU.

Create a `requirements.txt` containing the actual dependencies and, where appropriate, sensible minimum versions. Avoid unnecessary packages.

---

## 5. Functional Requirements and Implementation Steps

The agent must implement the project in the following order. Keep the source code readable and add short comments where they help a beginner understand the operation.

### Step 1 — Set up the project

- Create the project directory and the required files.
- Import the required libraries.
- Define a fixed random seed and a clearly named K value near the top of `main.py`.
- Create the `outputs/` directory automatically if it does not exist.
- Use paths relative to the project directory so that the program works when launched from that directory.

### Step 2 — Load the dataset

Load the dataset using:

```python
from sklearn.datasets import load_digits
```

Extract and retain:

- The image arrays.
- The flattened numerical feature data.
- The target digit labels.
- The image shape and class information.

Print a short dataset summary, including the number of samples, image dimensions, number of classes, and available digit labels. Do not hardcode dataset counts when they can be read from the loaded dataset.

### Step 3 — Explore and visualize sample images

- Display a grid of approximately 10 sample images.
- Show each image's actual label in its title.
- Use a grayscale color map and hide unnecessary axes.
- Save the figure as `outputs/dataset_samples.png`.
- Keep the layout clear enough to show in a screen recording.

### Step 4 — Preprocess the images

The images are 8 × 8 arrays. Convert each image into a one-dimensional feature vector of 64 values.

Normalize the pixel values by dividing by 16.0, because this dataset uses pixel intensities from 0 to 16. The resulting values will be in the range 0–1.

The agent should explain in the README that KNN compares numerical feature vectors, so each image is represented as a list of pixel values. Normalization puts the pixel values on a consistent scale.

Do not introduce complicated image processing or feature engineering. Flattening and normalization are sufficient for this assignment.

### Step 5 — Split into training and testing sets

Use Scikit-learn's `train_test_split`:

- 80% of the data for training.
- 20% of the data for testing.
- A fixed `random_state` for repeatable results.
- `stratify=labels` to preserve the class distribution in both sets.

Print the training and testing sample counts. Explain that training data contains labelled examples used as references, while testing data is held back to evaluate predictions on unseen examples.

### Step 6 — Implement KNN manually with NumPy

This is the central requirement of the assignment. The actual classifier must be written in the project source code.

Implement clear functions such as:

- `euclidean_distance(a, b)` — calculates the Euclidean distance between two feature vectors.
- `predict_one(x, X_train, y_train, k)` — predicts one image.
- `predict(X_test, X_train, y_train, k)` — predicts a collection of test images by calling `predict_one` for each test sample.

The algorithm must perform these operations:

1. Receive one test image as a 64-value feature vector.
2. Calculate its Euclidean distance from every training feature vector.
3. Identify the indices of the K smallest distances.
4. Retrieve the training labels at those indices.
5. Count the votes for each digit class.
6. Return the most frequently occurring label as the prediction.

Use the Euclidean distance formula:

\[
 d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
\]

NumPy operations should be used for the distance calculation and neighbor selection. A simple loop over test images is acceptable and keeps the process easy to explain. Avoid unnecessarily complicated optimization.

Use `np.argpartition` or a clear sorting approach to obtain the nearest neighbors. Use `np.bincount` and `argmax`, or another transparent majority-voting implementation. If a tie occurs, use a deterministic tie-breaking rule and document it briefly.

Set the initial value to `K = 3`. Keep it easy to change. Do not add a complex hyperparameter search. The agent may test K = 3 and K = 5 as a simple comparison, but the final run must clearly state which K value it uses.

**Prohibited:** Do not import, instantiate, or call `sklearn.neighbors.KNeighborsClassifier` or another library-provided KNN classifier. The KNN decision process must genuinely be implemented in this project.

### Step 7 — Generate test predictions

- Run the manual KNN implementation on the test set.
- Store the predicted labels.
- Keep the actual test labels alongside the predictions.
- Report that the model has been evaluated on the held-out test set, not on the training set.

### Step 8 — Evaluate the model

Use Scikit-learn's evaluation utilities to calculate:

- Overall accuracy.
- Confusion matrix.
- Classification report with precision, recall, and F1-score.

Display the results in a readable format. Save the confusion matrix as `outputs/confusion_matrix.png`.

The confusion matrix should:

- Include labels 0–9 on both axes.
- Have axis titles such as “Predicted label” and “Actual label”.
- Include a color scale and readable tick labels.
- Be saved at a resolution suitable for a report or video.

Do not invent or hardcode accuracy values. Run the actual implementation and report the measured result. If the accuracy is unexpectedly low, investigate preprocessing, the split, the distance calculation, and the voting logic before accepting the result.

### Step 9 — Visualize sample predictions

Display approximately 10–15 test images in a grid. For every image, show:

- The handwritten digit image.
- The actual label.
- The predicted label.
- A clear indication of whether the prediction is correct or incorrect.

Save this figure as `outputs/predictions.png`. Include a mixture of correct and incorrect examples when the test set provides them, without fabricating or altering predictions. The plot should be easy to understand in a five-minute presentation.

### Step 10 — Provide a clear final console summary

At the end of execution, print a concise summary with:

- Dataset name and number of samples.
- Image dimensions and number of classes.
- Training and testing sample counts.
- K value used.
- Actual test accuracy.
- Location of the generated output files.

The complete project must run from one command:

```bash
python main.py
```

---

## 6. Expected Project Structure

Create the project with a structure similar to this:

```text
KNN-Handwritten-Digit-Recognition/
│
├── main.py
├── requirements.txt
├── README.md
├── VIDEO_DEMONSTRATION_GUIDE.md
│
└── outputs/
    ├── dataset_samples.png
    ├── confusion_matrix.png
    └── predictions.png
```

This is enough for the assignment. Do not split the implementation into many files unless a clear need arises. The `outputs/` directory should be created automatically when the project runs; the image files should be generated by the program.

---

## 7. Documentation Deliverable: README.md

Create a complete but readable `README.md`. Write it for a student who knows basic Python but is still learning Machine Learning.

Include these sections:

### 7.1 Project overview

Describe the project's purpose and what it predicts.

### 7.2 Problem statement and real-life application

Explain handwritten digit recognition and where a similar capability can be useful, such as reading digits on forms, postal processing, or digitizing handwritten records. Avoid claiming that this small project is ready for real-world deployment.

### 7.3 KNN algorithm explained

Explain in plain language:

- KNN is a supervised learning algorithm.
- What “K” means.
- How a new sample is compared with training samples.
- What Euclidean distance measures.
- How the nearest neighbors are selected.
- How majority voting determines the predicted digit.

Include a small, easy numerical or conceptual example. Explain the formula and define its symbols.

### 7.4 Dataset description

Describe `load_digits()`, the 8 × 8 grayscale images, pixel values, and the ten digit classes. Obtain exact sample counts from the dataset rather than guessing.

### 7.5 Preprocessing and data splitting

Explain flattening (8 × 8 becomes 64 values), normalization (divide by 16), and the 80/20 train-test split. Explain the purpose of the fixed random seed and stratification in simple terms.

### 7.6 Implementation walkthrough

Describe the source code in execution order, including distance calculation, nearest-neighbor selection, majority voting, prediction, and evaluation. Point to the relevant function names in `main.py`.

### 7.7 Project structure

Explain what each file and folder is for.

### 7.8 Installation and operation guide

Provide exact, copyable commands. Include Windows PowerShell instructions and, where easy, equivalent macOS/Linux commands.

Suggested Windows setup:

```powershell
# Open a terminal in the project directory
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

If PowerShell activation is blocked by the system's execution policy, provide a simple alternative using Command Prompt:

```bat
.venv\Scripts\activate.bat
```

Also explain how to run the program again after setup: open a terminal in the project folder, activate the environment if needed, and run `python main.py`.

Explain what the user should see in the terminal and which figures will open or be saved.

### 7.9 Expected results

Explain the expected form of the output, not a fabricated exact result. Include:

- A dataset summary.
- Training/testing counts.
- The selected K value.
- A measured accuracy value from the actual test run.
- A classification report.
- A 10 × 10 confusion matrix.
- Sample predictions showing actual and predicted labels.
- The three saved figures in `outputs/`.

An accuracy range may be mentioned only as a rough expectation, clearly labelled as an estimate. The actual result from the completed run must be reported separately.

### 7.10 Limitations

Mention that:

- KNN compares a test sample with many training samples, so prediction can become slower as the dataset grows.
- Results can depend on the chosen K value and the distance measure.
- Flattening pixels does not understand shapes or spatial relationships in the way more advanced image models can.
- Handwriting styles and image quality can affect predictions.
- This is an educational demonstration, not a production-ready handwriting recognition service.

### 7.11 Conclusion

Summarize how the KNN algorithm was implemented and used to classify handwritten digits.

---

## 8. Video Demonstration Deliverable: VIDEO_DEMONSTRATION_GUIDE.md

Create a separate guide for a video of approximately five minutes. It must contain timestamps, what to show on screen, and a natural narration script that a college student can speak comfortably.

Keep the explanations accurate but simple. Do not write a long lecture. The code and generated outputs should be ready before recording.

Use this structure:

| Time | Section | What to show |
|---|---|---|
| 0:00–0:40 | Introduction | Project title, objective, and problem statement |
| 0:40–1:20 | KNN explanation | K, Euclidean distance, nearest neighbors, and majority voting |
| 1:20–2:00 | Dataset and preprocessing | Sample images, flattening, normalization, and train/test split |
| 2:00–3:20 | Implementation | Key KNN functions in the source code and running `python main.py` |
| 3:20–4:15 | Results | Accuracy, confusion matrix, and actual-versus-predicted images |
| 4:15–5:00 | Conclusion | What worked, what was learned, and a brief limitation |

For each section, provide:

1. A timestamp and target duration.
2. The exact screen or file to show.
3. The key points to explain.
4. A short, natural narration script.
5. Any preparation needed before recording.

Also include a short recording checklist, such as ensuring the terminal and plots are readable, closing unrelated windows, running the project once before recording, and keeping the video close to five minutes.

---

## 9. Code Quality and Simplicity Rules

Follow these requirements:

1. Keep the code beginner-friendly and use descriptive variable names.
2. Add useful comments, but do not comment every obvious line.
3. Prefer a small number of clear functions over unnecessary architecture.
4. Do not build a web application, desktop GUI, database, or API.
5. Do not add login, user accounts, deployment, cloud hosting, or unrelated features.
6. Do not use deep learning or a prebuilt KNN classifier.
7. Do not require a GPU or an external dataset download.
8. Keep dependencies minimal.
9. Use a fixed random state for reproducible results.
10. Use paths that work from the project directory and create `outputs/` when necessary.
11. Show useful error messages if a dependency is missing or execution fails.
12. Do not claim that the project was tested unless it was actually run.
13. Do not fabricate metrics, screenshots, or outputs.
14. Keep explanations consistent with what the source code actually does.

---

## 10. Testing and Acceptance Criteria

The project is complete only when the agent has checked the following items.

### Functionality

- [ ] Dataset loads successfully using `load_digits()`.
- [ ] Dataset summary is printed using values read from the dataset.
- [ ] Sample digit images are displayed and saved.
- [ ] Image features are flattened to 64 values each.
- [ ] Pixel values are normalized correctly.
- [ ] Data is split 80/20 with stratification and a fixed random state.
- [ ] KNN distance calculation is implemented manually using NumPy.
- [ ] Nearest neighbors are selected correctly.
- [ ] Majority voting produces a valid digit prediction.
- [ ] Predictions are generated for the held-out test set.
- [ ] Accuracy is calculated from actual test predictions.
- [ ] Classification report is generated.
- [ ] Confusion matrix is generated and saved.
- [ ] Actual-versus-predicted examples are displayed and saved.
- [ ] The program can be run with `python main.py`.

### Code integrity

- [ ] No `KNeighborsClassifier` or other prebuilt KNN classifier is used.
- [ ] No unnecessary dependencies or advanced frameworks are included.
- [ ] The source code is readable and explainable.
- [ ] The output folder is created automatically if missing.
- [ ] Re-running the program produces reproducible data splits and metrics.

### Documentation and presentation

- [ ] `README.md` contains setup, operation, explanation, and expected results.
- [ ] README accuracy matches the actual completed test run.
- [ ] `VIDEO_DEMONSTRATION_GUIDE.md` contains a complete five-minute plan and narration.
- [ ] The guide refers to the actual filenames and functions in the finished project.

### Final verification

Run the complete program in the target environment. Fix any errors found. If the agent cannot execute the code due to an environment restriction, it must state that limitation clearly and provide the exact command the student should run to verify it locally.

---

## 11. Final Handoff Instructions for the Coding Agent

Do not stop after creating a plan, pseudocode, or partial skeleton. Build the complete project in the working directory.

When implementation is finished:

1. Run the program from the project directory.
2. Confirm that the code completes without errors.
3. Confirm that all three output images are generated.
4. Record the actual measured test accuracy and ensure it is reflected in the README.
5. Check that the README setup and run commands match the actual project.
6. Check that the video guide refers to the actual code and output files.
7. Provide a concise handoff summary.

The final handoff must state:

- What files were created.
- What the implementation does.
- How the KNN logic is implemented manually.
- The actual measured test accuracy and K value.
- The exact command to run the project.
- Where the generated visualizations are saved.
- Whether the project was successfully executed and tested.
- Any known limitations or steps the student must complete manually.

**Final instruction:** Build the simplest correct, fully runnable project that satisfies this plan. The assignment is worth 8 marks. Prioritize understanding, correctness, and a clear five-minute demonstration over unnecessary features.
