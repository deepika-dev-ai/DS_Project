#!/usr/bin/env python3
"""
Student Academic Outcome Prediction: end-to-end multiclass ML pipeline.

Dataset:
  UCI Machine Learning Repository, dataset ID 697:
  "Predict Students' Dropout and Academic Success"

Target classes:
  Dropout, Enrolled, Graduate

Install:
  pip install ucimlrepo pandas numpy scikit-learn matplotlib seaborn joblib

Optional:
  pip install xgboost

Run:
  python student_outcome_pipeline.py

Use a local CSV instead:
  python student_outcome_pipeline.py --csv "student_data.csv" --target-column "Target"

Outputs are written to ./student_prediction_outputs/
"""

import argparse
import json
import os
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_SPLITS = 5
OUTPUT_DIR = Path("student_prediction_outputs")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate multiclass student outcome classifiers."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional path to a local CSV. If omitted, downloads UCI dataset 697.",
    )
    parser.add_argument(
        "--target-column",
        type=str,
        default=None,
        help="Target column name for a local CSV. If omitted, common names are detected.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(OUTPUT_DIR),
        help="Directory for tables, plots, model, and reports.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use fewer hyperparameter search iterations for a faster test run.",
    )
    return parser.parse_args()


def load_dataset(csv_path=None, target_column=None):
    """Load either a local CSV or the UCI dataset through ucimlrepo."""
    if csv_path:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")
        df = pd.read_csv(path)
        if target_column is None:
            candidates = ["Target", "target", "Outcome", "outcome", "Class", "class"]
            matches = [c for c in candidates if c in df.columns]
            if not matches:
                raise ValueError(
                    "Could not infer target column. Supply --target-column."
                )
            target_column = matches[0]
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' is not in the CSV.")
        X = df.drop(columns=[target_column])
        y = df[target_column]
        return X, y, df

    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise ImportError(
            "Package 'ucimlrepo' is required for automatic UCI download. "
            "Install it using: pip install ucimlrepo"
        ) from exc

    print("Downloading UCI dataset 697...")
    dataset = fetch_ucirepo(id=697)
    X = dataset.data.features.copy()
    y_data = dataset.data.targets.copy()

    if isinstance(y_data, pd.DataFrame):
        if y_data.shape[1] != 1:
            raise ValueError(f"Expected one target column; found {y_data.columns.tolist()}")
        y = y_data.iloc[:, 0]
    else:
        y = pd.Series(y_data, name="Target")

    # Keep a combined copy for descriptive analysis.
    df = X.copy()
    df["Target"] = y
    return X, y, df


def clean_inputs(X, y):
    """Basic structural cleaning; statistical imputation is learned inside pipelines."""
    X = X.copy()
    y = pd.Series(y).copy()

    # Remove rows with missing target labels; feature missingness is imputed in-fold.
    valid_target = y.notna()
    X = X.loc[valid_target].reset_index(drop=True)
    y = y.loc[valid_target].reset_index(drop=True)

    # Remove duplicate feature columns and fully duplicated records.
    X = X.loc[:, ~X.columns.duplicated()]
    combined = X.copy()
    combined["_target_for_duplicate_check_"] = y.astype(str)
    keep = ~combined.duplicated()
    X = X.loc[keep].reset_index(drop=True)
    y = y.loc[keep].reset_index(drop=True)

    # Convert numeric-looking columns to numeric; retain genuinely categorical fields.
    for col in X.columns:
        if X[col].dtype == "object":
            converted = pd.to_numeric(X[col], errors="coerce")
            if converted.notna().mean() >= 0.95:
                X[col] = converted

    # Drop columns that contain no usable information.
    all_missing = X.columns[X.isna().all()].tolist()
    constant = [
        c for c in X.columns
        if X[c].nunique(dropna=True) <= 1
    ]
    drop_cols = sorted(set(all_missing + constant))
    if drop_cols:
        print("Dropping all-missing/constant columns:", drop_cols)
        X = X.drop(columns=drop_cols)

    return X, y


def save_eda(X, y, df, out_dir):
    """Save descriptive statistics and exploratory plots."""
    out_dir.mkdir(parents=True, exist_ok=True)

    overview = pd.DataFrame({
        "Item": [
            "Number of records",
            "Number of input features",
            "Number of target classes",
            "Duplicate records after cleaning",
            "Missing feature values",
        ],
        "Value": [
            len(X),
            X.shape[1],
            y.nunique(),
            int(df.duplicated().sum()),
            int(X.isna().sum().sum()),
        ],
    })
    overview.to_csv(out_dir / "dataset_overview.csv", index=False)
    X.describe(include="all").transpose().to_csv(out_dir / "descriptive_statistics.csv")

    missing = (
        X.isna().sum()
        .rename("Missing_Count")
        .to_frame()
        .assign(Missing_Percentage=lambda d: 100 * d["Missing_Count"] / len(X))
        .sort_values("Missing_Count", ascending=False)
    )
    missing.to_csv(out_dir / "missing_values.csv")

    # Target distribution.
    counts = y.astype(str).value_counts()
    plt.figure(figsize=(8, 5))
    ax = sns.barplot(x=counts.index, y=counts.values)
    ax.set_title("Distribution of Student Academic Outcomes")
    ax.set_xlabel("Academic outcome")
    ax.set_ylabel("Number of students")
    for container in ax.containers:
        ax.bar_label(container)
    plt.tight_layout()
    plt.savefig(out_dir / "01_target_distribution.png", dpi=300)
    plt.close()

    # Missing-value plot (only if missing values exist).
    miss_plot = missing[missing["Missing_Count"] > 0]
    if not miss_plot.empty:
        plt.figure(figsize=(10, max(4, 0.35 * len(miss_plot))))
        sns.barplot(
            data=miss_plot.reset_index(names="Feature"),
            x="Missing_Count",
            y="Feature",
        )
        plt.title("Missing Values by Feature")
        plt.tight_layout()
        plt.savefig(out_dir / "02_missing_values.png", dpi=300)
        plt.close()

    # Numeric feature distributions: show up to 12 features with highest variance.
    numeric = X.select_dtypes(include=np.number)
    if not numeric.empty:
        selected = numeric.var(numeric_only=True).sort_values(ascending=False).head(12).index
        ncols = 3
        nrows = int(np.ceil(len(selected) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4 * nrows))
        axes = np.array(axes).reshape(-1)
        for ax, col in zip(axes, selected):
            sns.histplot(numeric[col].dropna(), kde=True, ax=ax)
            ax.set_title(str(col)[:35])
        for ax in axes[len(selected):]:
            ax.remove()
        fig.suptitle("Distributions of Selected Numeric Features", y=1.01)
        plt.tight_layout()
        plt.savefig(out_dir / "03_numeric_distributions.png", dpi=300, bbox_inches="tight")
        plt.close()

        # Correlation heatmap for the 20 most variable numeric features.
        corr_cols = numeric.var().sort_values(ascending=False).head(20).index
        corr = numeric[corr_cols].corr()
        plt.figure(figsize=(14, 11))
        sns.heatmap(corr, cmap="coolwarm", center=0, square=False)
        plt.title("Correlation Heatmap of Selected Numeric Features")
        plt.tight_layout()
        plt.savefig(out_dir / "04_correlation_heatmap.png", dpi=300)
        plt.close()

    print("\nDataset overview:")
    print(overview.to_string(index=False))
    print("\nClass distribution:")
    print(counts.to_string())


def build_preprocessor(X):
    """Build numeric and categorical preprocessing without fitting on test data."""
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    transformers = []
    if numeric_cols:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipe, numeric_cols))

    if categorical_cols:
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            # UCI dataset is numeric; this branch supports local CSV categorical fields.
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def model_definitions(quick=False):
    """Return estimators and compact hyperparameter search spaces."""
    iterations = 3 if quick else 8

    models = {
        "Logistic Regression": (
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            {
                "classifier__C": [0.1, 1.0, 5.0, 10.0],
                "classifier__solver": ["lbfgs"],
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            {
                "classifier__max_depth": [None, 5, 10, 20],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            {
                "classifier__max_depth": [None, 10, 20, 30],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
                "classifier__max_features": ["sqrt", "log2"],
            },
        ),
        "Extra Trees": (
            ExtraTreesClassifier(
                n_estimators=300,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            {
                "classifier__max_depth": [None, 10, 20, 30],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
                "classifier__max_features": ["sqrt", "log2"],
            },
        ),
        "SVM": (
            SVC(
                probability=True,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            {
                "classifier__C": [0.1, 1, 5, 10],
                "classifier__kernel": ["rbf", "linear"],
                "classifier__gamma": ["scale", "auto"],
            },
        ),
        "KNN": (
            KNeighborsClassifier(n_jobs=-1),
            {
                "classifier__n_neighbors": [3, 5, 7, 9, 11],
                "classifier__weights": ["uniform", "distance"],
                "classifier__p": [1, 2],
            },
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__max_depth": [2, 3],
            },
        ),
        "Hist Gradient Boosting": (
            HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__max_iter": [100, 200],
                "classifier__max_leaf_nodes": [15, 31],
                "classifier__l2_regularization": [0.0, 1.0],
            },
        ),
    }

    # XGBoost is optional; include it when installed.
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = (
            XGBClassifier(
                objective="multi:softprob",
                eval_metric="mlogloss",
                n_estimators=300,
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            {
                "classifier__max_depth": [3, 5, 7],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__subsample": [0.8, 1.0],
                "classifier__colsample_bytree": [0.8, 1.0],
            },
        )
    except ImportError:
        print("\nXGBoost is not installed; skipping it. Install with: pip install xgboost")

    return models, iterations


def evaluate_model(name, estimator, X_test, y_test, class_names):
    """Calculate multiclass metrics and return report/probabilities."""
    predictions = estimator.predict(X_test)

    result = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Balanced_Accuracy": balanced_accuracy_score(y_test, predictions),
        "Macro_Precision": precision_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "Macro_Recall": recall_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "Macro_F1": f1_score(y_test, predictions, average="macro", zero_division=0),
        "Weighted_F1": f1_score(
            y_test, predictions, average="weighted", zero_division=0
        ),
    }

    probabilities = None
    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(X_test)
        try:
            result["Macro_ROC_AUC_OVR"] = roc_auc_score(
                y_test,
                probabilities,
                multi_class="ovr",
                average="macro",
            )
        except ValueError:
            result["Macro_ROC_AUC_OVR"] = np.nan
    else:
        result["Macro_ROC_AUC_OVR"] = np.nan

    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    return result, predictions, probabilities, report


def plot_confusion_matrix(y_test, predictions, class_names, out_dir, model_name):
    cm = confusion_matrix(y_test, predictions, labels=np.arange(len(class_names)))
    fig, ax = plt.subplots(figsize=(7, 6))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    display.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    plt.savefig(out_dir / "07_best_model_confusion_matrix.png", dpi=300)
    plt.close()
    pd.DataFrame(
        cm,
        index=[f"Actual_{c}" for c in class_names],
        columns=[f"Predicted_{c}" for c in class_names],
    ).to_csv(out_dir / "best_model_confusion_matrix.csv")


def plot_roc_curves(y_test, probabilities, class_names, out_dir, model_name):
    if probabilities is None:
        return
    y_bin = label_binarize(y_test, classes=np.arange(len(class_names)))
    plt.figure(figsize=(8, 6))
    for i, class_name in enumerate(class_names):
        try:
            RocCurveDisplay.from_predictions(
                y_bin[:, i],
                probabilities[:, i],
                name=f"{class_name} (OvR)",
                ax=plt.gca(),
            )
        except ValueError:
            continue
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.title(f"One-vs-Rest ROC Curves — {model_name}")
    plt.tight_layout()
    plt.savefig(out_dir / "08_best_model_roc_curves.png", dpi=300)
    plt.close()


def plot_model_comparison(results_df, out_dir):
    metrics = [
        "Accuracy",
        "Balanced_Accuracy",
        "Macro_F1",
        "Weighted_F1",
        "Macro_ROC_AUC_OVR",
    ]
    available = [m for m in metrics if m in results_df.columns]
    long_df = results_df.melt(
        id_vars="Model",
        value_vars=available,
        var_name="Metric",
        value_name="Score",
    )
    plt.figure(figsize=(13, 6))
    sns.barplot(data=long_df, x="Model", y="Score", hue="Metric")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=30, ha="right")
    plt.title("Comparative Performance of Multiclass Classifiers")
    plt.tight_layout()
    plt.savefig(out_dir / "05_model_comparison.png", dpi=300)
    plt.close()

    sorted_df = results_df.sort_values("Macro_F1", ascending=False)
    plt.figure(figsize=(10, 5))
    sns.barplot(data=sorted_df, x="Macro_F1", y="Model")
    plt.xlim(0, 1.05)
    plt.title("Models Ranked by Test Macro-F1")
    plt.tight_layout()
    plt.savefig(out_dir / "06_model_ranking_macro_f1.png", dpi=300)
    plt.close()


def plot_permutation_importance(best_model, X_test, y_test, out_dir):
    """Model-agnostic feature importance using held-out test data."""
    print("\nCalculating permutation importance for the selected model...")
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance_Mean": perm.importances_mean,
        "Importance_Std": perm.importances_std,
    }).sort_values("Importance_Mean", ascending=False)

    importance.to_csv(out_dir / "permutation_feature_importance.csv", index=False)
    top = importance.head(20).sort_values("Importance_Mean")
    plt.figure(figsize=(10, 8))
    plt.barh(top["Feature"].astype(str), top["Importance_Mean"], xerr=top["Importance_Std"])
    plt.xlabel("Decrease in macro-F1 after permutation")
    plt.title("Permutation Feature Importance — Selected Model")
    plt.tight_layout()
    plt.savefig(out_dir / "09_permutation_feature_importance.png", dpi=300)
    plt.close()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("STUDENT ACADEMIC OUTCOME PREDICTION — MULTICLASS ML PIPELINE")
    print("=" * 72)

    X, y, raw_df = load_dataset(args.csv, args.target_column)
    X, y = clean_inputs(X, y)

    # Normalize target labels without changing their semantic names.
    y = y.astype(str).str.strip()
    print(f"\nLoaded data: {X.shape[0]} records, {X.shape[1]} features")
    print("Target labels:", sorted(y.unique().tolist()))

    expected = {"Dropout", "Enrolled", "Graduate"}
    observed = set(y.unique())
    if observed != expected:
        print(
            "\nWARNING: The observed target labels differ from the expected "
            f"three classes. Observed={observed}. The pipeline will use "
            "the classes present in the loaded data."
        )

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    class_names = label_encoder.classes_.tolist()

    # EDA is performed before train/test split for descriptive reporting only.
    save_eda(X, y, raw_df, out_dir)

    # Stratified holdout ensures all outcome classes are represented.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_encoded,
    )

    print(f"\nTraining records: {len(X_train)}")
    print(f"Testing records : {len(X_test)}")
    print(f"Cross-validation: {CV_SPLITS}-fold stratified CV")
    print("Primary selection metric: Macro-F1")

    preprocessor = build_preprocessor(X_train)
    model_specs, n_iter = model_definitions(args.quick)
    cv = StratifiedKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    result_rows = []
    fitted_models = {}
    reports = {}
    predictions_by_model = {}
    probabilities_by_model = {}
    search_summaries = []

    for model_name, (classifier, param_distributions) in model_specs.items():
        print("\n" + "-" * 72)
        print(f"Training: {model_name}")
        pipeline = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", classifier),
        ])

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring="f1_macro",
            cv=cv,
            refit=True,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=0,
            error_score="raise",
        )

        search.fit(X_train, y_train)
        best_estimator = search.best_estimator_
        fitted_models[model_name] = best_estimator

        result, predictions, probabilities, report = evaluate_model(
            model_name, best_estimator, X_test, y_test, class_names
        )
        result["CV_Best_Macro_F1"] = search.best_score_
        result_rows.append(result)
        reports[model_name] = report
        predictions_by_model[model_name] = predictions
        probabilities_by_model[model_name] = probabilities

        search_summaries.append({
            "Model": model_name,
            "Best_CV_Macro_F1": search.best_score_,
            "Best_Parameters": json.dumps(search.best_params_, default=str),
        })

        print(f"Best CV macro-F1 : {search.best_score_:.4f}")
        print(f"Test accuracy    : {result['Accuracy']:.4f}")
        print(f"Test macro-F1    : {result['Macro_F1']:.4f}")
        print(f"Best parameters  : {search.best_params_}")

    results_df = pd.DataFrame(result_rows).sort_values(
        by="CV_Best_Macro_F1", ascending=False
    ).reset_index(drop=True)
    results_df.to_csv(out_dir / "model_comparison_results.csv", index=False)
    pd.DataFrame(search_summaries).to_csv(
        out_dir / "hyperparameter_search_summary.csv", index=False
    )

    # Export class-wise precision/recall/F1 for every model.
    class_report_rows = []
    for model_name, report in reports.items():
        for class_name in class_names:
            row = report[class_name].copy()
            row["Model"] = model_name
            row["Class"] = class_name
            class_report_rows.append(row)
    pd.DataFrame(class_report_rows).to_csv(
        out_dir / "class_wise_classification_report.csv", index=False
    )

    plot_model_comparison(results_df, out_dir)

    # Select the final model using training-only cross-validation, not test performance.
    # The held-out test set is used once for final unbiased evaluation.
    best_name = results_df.iloc[0]["Model"]
    best_model = fitted_models[best_name]
    best_predictions = predictions_by_model[best_name]
    best_probabilities = probabilities_by_model[best_name]

    print("\n" + "=" * 72)
    print(f"BEST MODEL SELECTED BY CROSS-VALIDATION MACRO-F1: {best_name}")
    print("=" * 72)
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nBest model classification report:")
    print(classification_report(
        y_test,
        best_predictions,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0,
    ))

    plot_confusion_matrix(
        y_test, best_predictions, class_names, out_dir, best_name
    )
    plot_roc_curves(
        y_test, best_probabilities, class_names, out_dir, best_name
    )
    plot_permutation_importance(best_model, X_test, y_test, out_dir)

    # Save predictions and class probabilities for error analysis.
    prediction_output = pd.DataFrame({
        "Actual": label_encoder.inverse_transform(y_test),
        "Predicted": label_encoder.inverse_transform(best_predictions),
    }, index=X_test.index)
    if best_probabilities is not None:
        for idx, class_name in enumerate(class_names):
            prediction_output[f"Probability_{class_name}"] = best_probabilities[:, idx]
    prediction_output.to_csv(out_dir / "best_model_test_predictions.csv", index=False)

    # Save deployable pipeline and label encoder.
    joblib.dump(best_model, out_dir / "best_student_outcome_model.joblib")
    joblib.dump(label_encoder, out_dir / "target_label_encoder.joblib")

    metadata = {
        "dataset": (
            "Local CSV" if args.csv else
            "UCI Predict Students' Dropout and Academic Success (ID 697)"
        ),
        "records_after_cleaning": int(len(X)),
        "number_of_features": int(X.shape[1]),
        "classes": class_names,
        "train_test_split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
        },
        "cross_validation": {
            "type": "StratifiedKFold",
            "folds": CV_SPLITS,
            "random_state": RANDOM_STATE,
        },
        "primary_selection_metric": "Cross-validation Macro-F1 (training set)",
        "selected_model": best_name,
        "selected_model_test_metrics": results_df.iloc[0].to_dict(),
        "note": (
            "If semester performance variables are included, this is not an "
            "enrolment-time prediction model. Interpret prediction timing "
            "according to feature availability."
        ),
    }
    with open(out_dir / "experiment_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, default=str)

    print("\nCompleted. All outputs saved to:", out_dir.resolve())
    print("\nMain output files:")
    for filename in [
        "dataset_overview.csv",
        "descriptive_statistics.csv",
        "model_comparison_results.csv",
        "class_wise_classification_report.csv",
        "hyperparameter_search_summary.csv",
        "best_model_confusion_matrix.csv",
        "permutation_feature_importance.csv",
        "best_model_test_predictions.csv",
        "best_student_outcome_model.joblib",
        "01_target_distribution.png",
        "05_model_comparison.png",
        "07_best_model_confusion_matrix.png",
        "08_best_model_roc_curves.png",
        "09_permutation_feature_importance.png",
    ]:
        if (out_dir / filename).exists():
            print(" -", filename)


if __name__ == "__main__":
    main()
