"""
Titanic ML Project (end-to-end)
- Implements Logistic Regression from scratch (NumPy)
- Trains scikit-learn LogisticRegression, DecisionTree, RandomForest, XGBoost
- Performs k-Fold cross-validation for sklearn models and scratch model
- Hyperparameter tuning (GridSearchCV) for RandomForest and XGBoost
- Plots: loss curve (scratch), model comparison bar chart, ROC curves
- Saves best models and scaler

Usage:
- Place Titanic 'train.csv' (Kaggle) in the same folder or provide path.
- Run: python titanic_ml_project.py --data_path train.csv

Dependencies: numpy,pandas,scikit-learn,xgboost,matplotlib,seaborn,joblib
"""

import argparse
import os
import warnings
from pprint import pprint

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression as SklearnLogistic
from sklearn.metrics import (accuracy_score, auc, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, KFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


# ------------------------ Scratch Logistic Regression ------------------------
class LogisticRegressionScratch:
    """A simple logistic regression implemented with batch gradient descent.
    Tracks training loss per iteration.
    """

    def __init__(self, lr=0.01, n_iters=2000, fit_intercept=True, verbose=False):
        self.lr = lr
        self.n_iters = n_iters
        self.fit_intercept = fit_intercept
        self.verbose = verbose
        self.weights = None
        self.bias = None
        self.losses = []

    @staticmethod
    def sigmoid(z):
        return 1 / (1 + np.exp(-z))

    @staticmethod
    def compute_loss(y_true, y_pred, eps=1e-9):
        n = len(y_true)
        loss = - (1.0 / n) * np.sum(y_true * np.log(y_pred + eps) + (1 - y_true) * np.log(1 - y_pred + eps))
        return loss

    def fit(self, X, y):
        n_samples, n_features = X.shape
        # init
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for i in range(self.n_iters):
            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = self.sigmoid(linear_model)

            # gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)

            # update
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

            # loss
            loss = self.compute_loss(y, y_pred)
            self.losses.append(loss)

            if self.verbose and (i % (self.n_iters // 10) == 0 or i == self.n_iters - 1):
                print(f"Iter {i+1}/{self.n_iters} - loss: {loss:.6f}")

    def predict_proba(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        return self.sigmoid(linear_model)

    def predict(self, X, threshold=0.5):
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)


# ------------------------ Data handling & preprocessing ------------------------

def load_titanic(path):
    df = pd.read_csv(path)
    return df


def preprocess_titanic(df):
    """Basic feature engineering for Titanic dataset.
    Returns feature matrix X and target y and fitted preprocessing pipeline for reuse.
    """
    data = df.copy()

    # Feature engineering: Title from Name
    data['Title'] = data['Name'].apply(lambda x: x.split(',')[1].split('.')[0].strip())

    # Group rare titles
    title_map = {
        'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs',
        'Lady': 'Rare', 'Countess': 'Rare', 'Dona': 'Rare',
        'Dr': 'Rare', 'Rev': 'Rare', 'Col': 'Rare', 'Major': 'Rare', 'Sir': 'Rare', 'Jonkheer': 'Rare',
        'Don': 'Rare', 'Capt': 'Rare'
    }
    data['Title'] = data['Title'].replace(title_map)

    # Family size
    data['FamilySize'] = data['SibSp'] + data['Parch'] + 1

    # Is alone
    data['IsAlone'] = (data['FamilySize'] == 1).astype(int)

    # Drop columns we won't use directly
    data = data.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)

    # Target
    if 'Survived' in data.columns:
        y = data['Survived'].values
        X = data.drop('Survived', axis=1)
    else:
        y = None
        X = data

    # Define preprocessing for numerical and categorical
    numeric_features = ['Age', 'Fare', 'FamilySize']
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_features = ['Pclass', 'Sex', 'Embarked', 'Title', 'IsAlone']
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    # fit_transform if target present
    if y is not None:
        X_processed = preprocessor.fit_transform(X)
    else:
        X_processed = preprocessor.transform(X)

    return X_processed, y, preprocessor


# ------------------------ Evaluation helpers ------------------------

def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    
    # Handle probability output properly
    y_proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)
        if proba.ndim == 1:
            # scratch model → 1D output
            y_proba = proba
        else:
            # sklearn models → 2D output
            y_proba = proba[:, 1]

    acc = accuracy_score(y_test, y_pred)
    print(f"\n=== {name} ===")
    print("Accuracy:", acc)
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))
    
    if y_proba is not None:
        roc_auc = roc_auc_score(y_test, y_proba)
        print("ROC AUC:", roc_auc)
    else:
        roc_auc = None

    return acc, roc_auc, y_pred, y_proba



# ------------------------ Cross-validation for scratch model ------------------------
def kfold_cv_scratch(model_class, X, y, k=5, **model_kwargs):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    accs = []
    for train_index, test_index in kf.split(X):
        X_tr, X_val = X[train_index], X[test_index]
        y_tr, y_val = y[train_index], y[test_index]
        model = model_class(**model_kwargs)
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_val)
        accs.append(accuracy_score(y_val, y_pred))
    return np.array(accs)


# ------------------------ Main workflow ------------------------

def main(args):
    # 1) Load
    print("Loading data from:", args.data_path)
    df = load_titanic(args.data_path)
    print("Raw shape:", df.shape)

    # 2) Preprocess
    X, y, preprocessor = preprocess_titanic(df)
    print("Processed feature matrix shape:", X.shape)

    # 3) Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4) Scratch Logistic Regression
    print("\nTraining scratch Logistic Regression...")
    scratch = LogisticRegressionScratch(lr=args.lr, n_iters=args.n_iters, verbose=args.verbose)
    scratch.fit(X_train, y_train)

    # evaluate scratch
    scratch_acc, scratch_auc, _, scratch_proba = evaluate_model("Scratch LogisticRegression", scratch, X_test, y_test)

    # 5) sklearn Logistic Regression
    print("\nTraining scikit-learn Logistic Regression...")
    sklearn_log = SklearnLogistic(max_iter=2000)
    sklearn_log.fit(X_train, y_train)
    sk_acc, sk_auc, _, sk_proba = evaluate_model("Sklearn LogisticRegression", sklearn_log, X_test, y_test)

    # 6) Decision Tree
    print("\nTraining Decision Tree...")
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    dt_acc, dt_auc, _, dt_proba = evaluate_model("Decision Tree", dt, X_test, y_test)

    # 7) Random Forest + GridSearchCV
    print("\nTraining Random Forest with GridSearchCV (this may take a while)...")
    rf = RandomForestClassifier(random_state=42)
    rf_param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [None, 5, 10],
        'min_samples_split': [2, 5]
    }
    rf_gs = GridSearchCV(rf, rf_param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=0)
    rf_gs.fit(X_train, y_train)
    print("Random Forest best params:")
    pprint(rf_gs.best_params_)
    best_rf = rf_gs.best_estimator_
    rf_acc, rf_auc, _, rf_proba = evaluate_model("Random Forest (best)", best_rf, X_test, y_test)

    # 8) XGBoost + GridSearchCV
    print("\nTraining XGBoost with GridSearchCV (this may take a while)...")
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    xgb_param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5],
        'learning_rate': [0.1, 0.01]
    }
    xgb_gs = GridSearchCV(xgb, xgb_param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=0)
    xgb_gs.fit(X_train, y_train)
    print("XGBoost best params:")
    pprint(xgb_gs.best_params_)
    best_xgb = xgb_gs.best_estimator_
    xgb_acc, xgb_auc, _, xgb_proba = evaluate_model("XGBoost (best)", best_xgb, X_test, y_test)

    # 9) k-Fold CV comparison for sklearn models
    print("\nPerforming k-Fold CV (k=5) for sklearn models...")
    k = 5
    models_for_cv = {
        'SklearnLogistic': sklearn_log,
        'DecisionTree': dt,
        'RandomForest': best_rf,
        'XGBoost': best_xgb
    }
    cv_results = {}
    for name, model in models_for_cv.items():
        scores = cross_val_score(model, X, y, cv=KFold(n_splits=k, shuffle=True, random_state=42), scoring='accuracy', n_jobs=-1)
        cv_results[name] = scores
        print(f"{name} CV accuracy: mean={scores.mean():.4f}, std={scores.std():.4f}")

    # Perform k-fold for scratch model (manual)
    print("\nPerforming k-Fold CV for scratch Logistic Regression (this will train from scratch k times)...")
    scratch_cv_scores = kfold_cv_scratch(LogisticRegressionScratch, X, y, k=k, lr=args.lr, n_iters=args.n_iters)
    print(f"Scratch Logistic CV accuracy: mean={scratch_cv_scores.mean():.4f}, std={scratch_cv_scores.std():.4f}")

    # 10) Save best models & preprocessor
    os.makedirs('models', exist_ok=True)
    joblib.dump(preprocessor, 'models/preprocessor.joblib')
    joblib.dump(scratch, 'models/scratch_logistic.joblib')
    joblib.dump(sklearn_log, 'models/sklearn_logistic.joblib')
    joblib.dump(best_rf, 'models/random_forest_best.joblib')
    joblib.dump(best_xgb, 'models/xgb_best.joblib')
    print('\nSaved models to ./models/')

    # 11) Plots: loss curve, bar chart of accuracies, ROC curves
    # Loss curve
    plt.figure(figsize=(8, 5))
    plt.plot(scratch.losses)
    plt.xlabel('Iteration')
    plt.ylabel('Binary Cross-Entropy Loss')
    plt.title('Scratch Logistic Regression - Training Loss')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('loss_curve.png', dpi=150)
    print('Saved loss_curve.png')

    # Bar chart: test accuracies
    acc_names = ['Scratch', 'SklearnLogistic', 'DecisionTree', 'RandomForest', 'XGBoost']
    acc_vals = [scratch_acc, sk_acc, dt_acc, rf_acc, xgb_acc]
    plt.figure(figsize=(8, 5))
    sns.barplot(x=acc_names, y=acc_vals)
    plt.ylim(0, 1)
    plt.ylabel('Test Accuracy')
    plt.title('Model Comparison - Test Accuracy')
    plt.tight_layout()
    plt.savefig('model_comparison_accuracy.png', dpi=150)
    print('Saved model_comparison_accuracy.png')

    # ROC curves
    plt.figure(figsize=(8, 6))
    for label, proba in [('Scratch', scratch_proba),
                         ('SklearnLogistic', sk_proba),
                         ('DecisionTree', dt_proba),
                         ('RandomForest', rf_proba),
                         ('XGBoost', xgb_proba)]:
        if proba is None:
            continue
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{label} (AUC = {roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('roc_curves.png', dpi=150)
    print('Saved roc_curves.png')

    # 12) Summarize results in a small table
    summary = {
        'Model': acc_names,
        'Test Accuracy': acc_vals,
        'Test ROC AUC': [scratch_auc, sk_auc, dt_auc, rf_auc, xgb_auc]
    }
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv('models/summary_results.csv', index=False)
    print('\nSaved summary_results.csv')

    print('\nAll done. Outputs:')
    print('- models/ (preprocessor + models)')
    print('- loss_curve.png')
    print('- model_comparison_accuracy.png')
    print('- roc_curves.png')
    print('- models/summary_results.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='train.csv', help='Path to Titanic train.csv')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate for scratch logistic')
    parser.add_argument('--n_iters', type=int, default=2000, help='Number of iterations for scratch logistic')
    parser.add_argument('--verbose', action='store_true', help='Verbose for scratch training')
    args = parser.parse_args()

    main(args)
