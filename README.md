# Comparative Study of Logistic Regression (Scratch vs. scikit-learn) – Titanic Survival Prediction

An end-to-end machine learning project focused on understanding **Logistic Regression from first principles** and comparing a custom NumPy implementation against established machine learning algorithms.

The project uses the **Titanic: Machine Learning from Disaster** dataset and evaluates Logistic Regression, Decision Tree, Random Forest, and XGBoost using cross-validation and multiple performance metrics.

---

## 🚀 Project Overview

Rather than treating machine learning models as black boxes, this project focuses on understanding the underlying optimization process by implementing **Logistic Regression from scratch using NumPy**.

The scratch implementation includes:

* Sigmoid activation
* Binary cross-entropy loss
* Batch gradient descent
* Analytical gradient computation
* Iterative parameter optimization
* Probability-based predictions

The implementation is then benchmarked against optimized implementations from **scikit-learn** and **XGBoost**.

---

## 🎯 Objectives

* Implement Logistic Regression completely from scratch using NumPy.
* Understand gradient descent and loss minimization.
* Build a complete preprocessing pipeline for mixed numerical and categorical data.
* Compare classical ML algorithms on the same dataset.
* Evaluate model generalization using k-Fold Cross-Validation.
* Perform hyperparameter tuning for ensemble models.
* Analyze model performance using ROC curves, confusion matrices, and loss curves.
* Generate a Kaggle-compatible prediction submission.

---

## 📊 Dataset

The project uses the **Titanic: Machine Learning from Disaster** dataset from Kaggle.

The dataset contains information about passengers aboard the Titanic, including:

* Passenger class
* Sex
* Age
* Number of siblings/spouses
* Number of parents/children
* Ticket fare
* Port of embarkation
* Cabin information
* Passenger name

### Target

`Survived`

| Value | Meaning         |
| ----- | --------------- |
| `0`   | Did not survive |
| `1`   | Survived        |

Training dataset:

```text
891 passengers
12 original columns
```

After feature engineering and preprocessing:

```text
891 samples
19 model features
```

---

## 🧠 Feature Engineering

Several additional features are extracted to improve the representation of passenger information.

### Title Extraction

Passenger titles are extracted from the `Name` column.

Examples:

```text
Mr
Miss
Mrs
Master
Rare
```

Rare titles are grouped together to reduce unnecessary categorical dimensions.

### Family Size

```text
FamilySize = SibSp + Parch + 1
```

### IsAlone

A binary feature indicating whether the passenger was travelling alone.

```text
IsAlone = 1  → FamilySize == 1
IsAlone = 0  → FamilySize > 1
```

### Removed Features

Identifiers and high-cardinality fields that are not directly useful for prediction are removed, including:

```text
PassengerId
Name
Ticket
Cabin
```

---

## ⚙️ Data Preprocessing

The preprocessing pipeline handles both numerical and categorical features.

### Numerical Features

* Missing-value imputation
* Standardization

### Categorical Features

* Missing-value imputation
* One-hot encoding

Implemented using:

```python
ColumnTransformer
```

The preprocessing pipeline is designed so that transformations are fitted using training data and then applied to validation/test data.

---

# 🧮 Logistic Regression From Scratch

The core component of this project is a custom implementation of Logistic Regression using only **NumPy** for the model itself.

### Sigmoid Function

The model converts the linear output into a probability:

```text
σ(z) = 1 / (1 + e⁻ᶻ)
```

where:

```text
z = Xw + b
```

### Binary Cross-Entropy

The optimization objective is:

```text
L = -1/m Σ [y log(p) + (1-y) log(1-p)]
```

### Gradient Descent

The parameters are updated iteratively:

```text
w = w - α ∂L/∂w
```

```text
b = b - α ∂L/∂b
```

where `α` is the learning rate.

The training process records the loss after every iteration, allowing the convergence behavior to be visualized.

---

# 🤖 Models Compared

The following models are evaluated using the same feature representation:

| Model                         | Implementation              |
| ----------------------------- | --------------------------- |
| Logistic Regression (Scratch) | Custom NumPy implementation |
| Logistic Regression           | scikit-learn                |
| Decision Tree                 | scikit-learn                |
| Random Forest                 | scikit-learn                |
| XGBoost                       | XGBoost                     |

This allows comparison between a manually implemented optimization algorithm and optimized production-grade ML implementations.

---

# 🔍 Model Evaluation

Models are evaluated using multiple metrics rather than accuracy alone.

### Metrics

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Confusion Matrix

### Cross-Validation

Models are evaluated using:

```text
5-Fold Cross-Validation
```

This provides a more reliable estimate of model generalization than relying only on a single train/test split.

---

# 📈 Results

The current experiment produced the following 5-fold cross-validation results:

| Model                              | Mean Accuracy | Std. Dev. |
| ---------------------------------- | ------------: | --------: |
| Random Forest                      |    **83.39%** |     2.23% |
| XGBoost                            |    **83.05%** |     1.94% |
| Logistic Regression (scikit-learn) |    **82.83%** |     2.54% |
| Logistic Regression (Scratch)      |    **81.03%** |     2.73% |
| Decision Tree                      |    **77.55%** |     2.32% |

The scratch implementation achieves performance reasonably close to the optimized scikit-learn implementation while providing complete visibility into the optimization process.

---

# 📊 Visualizations

The project generates several visualizations for analyzing model behavior.

### Loss Convergence

Tracks the Binary Cross-Entropy loss during training of the scratch Logistic Regression implementation.

Generated file:
![Loss Curve](loss_curve.png)

### Model Accuracy Comparison

Compares the performance of the different models.

Generated file:
![Model Comparison]model_comparison_accuracy.png


### ROC Curves

Compares the classification performance of the models across different probability thresholds.

Generated file:

```text
![ROC Curves](roc_curves.png)
```

---

# 🗂️ Project Structure

```text
Titanic/
│
├── titanic.py
├── train.csv
├── test.csv
├── gender_submission.csv
│
├── loss_curve.png
├── model_comparison_accuracy.png
├── roc_curves.png
│
├── models/
│   ├── scratch_logistic_regression.pkl
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   └── summary_results.csv
│
├── titanic_xgb_submission.csv
│
└── README.md
```

---

# 🛠️ Tech Stack

### Programming

* Python

### Machine Learning

* NumPy
* Pandas
* scikit-learn
* XGBoost

### Data Processing

* ColumnTransformer
* SimpleImputer
* StandardScaler
* OneHotEncoder

### Visualization

* Matplotlib
* Seaborn

### Development

* Git
* GitHub

---

# ▶️ Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd Titanic
```

Install the required dependencies:

```bash
pip install numpy pandas scikit-learn xgboost matplotlib seaborn
```

---

# ▶️ Running the Project

Run the main script:

```bash
python titanic.py
```

The program will:

1. Load the Titanic dataset.
2. Perform feature engineering.
3. Preprocess numerical and categorical features.
4. Split the dataset into training and testing sets.
5. Train Logistic Regression from scratch.
6. Train scikit-learn Logistic Regression.
7. Train Decision Tree.
8. Tune and train Random Forest.
9. Tune and train XGBoost.
10. Perform 5-fold cross-validation.
11. Generate evaluation metrics.
12. Generate visualization plots.
13. Save trained models.
14. Generate a Kaggle-compatible submission file.

---

# 📦 Output Files

After execution, the project generates:

```text
loss_curve.png
model_comparison_accuracy.png
roc_curves.png
```

and trained models inside:

```text
models/
```

A Kaggle-ready prediction file is generated as:

```text
titanic_xgb_submission.csv
```

The original:

```text
gender_submission.csv
```

is the sample submission provided by Kaggle and is not used as training data.

---

# 💡 Key Learnings

This project helped demonstrate the complete machine learning workflow:

```text
Raw Dataset
     ↓
Feature Engineering
     ↓
Data Preprocessing
     ↓
Train / Test Split
     ↓
Model Training
     ↓
Hyperparameter Tuning
     ↓
Cross-Validation
     ↓
Model Evaluation
     ↓
Visualization
     ↓
Final Prediction
```

More importantly, implementing Logistic Regression from scratch provided an understanding of what happens underneath high-level machine learning libraries:

```text
Input Features
      ↓
Linear Combination
      ↓
Sigmoid
      ↓
Predicted Probability
      ↓
Binary Cross-Entropy
      ↓
Gradient Computation
      ↓
Parameter Update
      ↓
Repeat
```

---

# 🔬 Future Improvements

Possible extensions include:

* Implementing additional algorithms from scratch.
* Adding L1/L2 regularization to the scratch Logistic Regression model.
* Implementing mini-batch and stochastic gradient descent.
* Performing systematic feature selection.
* Adding calibration analysis for predicted probabilities.
* Comparing additional ensemble methods.
* Deploying the final model as a lightweight web application.

---

## 👨‍💻 Author

**Raunak Vernekar**

B.Tech Mechanical Engineering
Indian Institute of Technology Hyderabad
