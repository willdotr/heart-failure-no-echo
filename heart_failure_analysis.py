import marimo

__generated_with = "0.26.0"
app = marimo.App()


@app.cell
def _(mo):
    mo.md("""
    # CAI 5735 Final Project – Predicting Heart Failure Mortality Without an Echocardiogram

    Group members: Cristobal Gonzalez, Edgar Ocasio-Arce, Willie Robinson

    GitHub repository: [link to be added]
    """)


@app.cell
def _(mo):
    mo.md("""
    ## Research Question

    How accurately can routine blood work and basic patient info (serum creatinine, serum sodium, CPK, platelets, anaemia, age, sex) predict death in heart failure patients when ejection fraction isn't available?

    Ejection fraction requires an echocardiogram, which many rural and low-resource clinics don't have, but almost every clinic can run a basic blood panel.
    """)


@app.cell
def _(mo):
    mo.md("""
    ## Dataset

    299 heart failure patients from the Faisalabad Institute of Cardiology and Allied Hospital, Faisalabad, Pakistan (2015). Outcome is DEATH_EVENT (1 = died during follow-up).

    Citation: Heart Failure Clinical Records [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5Z89R
    """)


@app.cell
def _():
    import marimo as mo  # Render Markdown and notebook output.
    import pandas as pd  # Load and inspect the patient table.
    import numpy as np  # Support numerical work in later sections.
    import matplotlib.pyplot as plt  # Create charts in later sections.

    return mo, pd, plt


@app.cell
def _(mo, pd):
    # Load the provided records and inspect their size and first rows before analysis.
    df = pd.read_csv("data/heart_failure_clinical_records_dataset.csv")
    mo.vstack([mo.md(f"Shape: {df.shape}"), df.head()])
    return (df,)


@app.cell
def _(mo):
    mo.md("""
    ## Data Preparation
    """)


@app.cell
def _(mo):
    mo.md("""
    The `time` column records the length of follow-up. Patients who died have shorter follow-up because they died, so keeping this column would leak the outcome into the predictors and inflate accuracy.
    """)


@app.cell
def _(df, mo):
    # Remove follow-up time to prevent outcome leakage, then check dimensions and missing data.
    df_model = df.drop(columns=["time"])
    mo.md(f"Shape after dropping time: {df_model.shape}  \nTotal missing values: {df_model.isna().sum().sum()}")
    return (df_model,)


@app.cell
def _(df_model, mo, pd, plt):
    # About 32% died, so accuracy alone can mislead when the classes are imbalanced.
    balance_counts = df_model["DEATH_EVENT"].value_counts().reindex([0, 1], fill_value=0)
    balance_percentages = 100 * balance_counts / len(df_model)
    balance_table = pd.DataFrame({"Count": balance_counts, "Percentage": balance_percentages.round(1)})
    balance_table.index = ["Survived (0)", "Died (1)"]
    balance_fig, balance_ax = plt.subplots()
    balance_ax.bar(balance_table.index, balance_table["Count"])
    balance_ax.set_ylabel("Patient count")
    balance_ax.set_title("DEATH_EVENT class balance")
    mo.vstack([balance_table, balance_fig])


@app.cell
def _(mo):
    mo.md("""
    Two data quirks: `platelets = 263358.03` appears many times, and `age = 60.667` appears twice. These are likely values the original researchers filled in for missing data. We keep them as-is.
    """)


@app.cell
def _(mo):
    mo.md("""
    We compare two feature sets:

    - `labs_features` (no echocardiogram): `serum_creatinine`, `serum_sodium`, `creatinine_phosphokinase`, `platelets`, `anaemia`, `age`, `sex`.
    - `echo_features`: the same seven features plus `ejection_fraction`.

    The response variable is `DEATH_EVENT`. Comparing the two sets shows how much predictive performance is lost when ejection fraction is unavailable, which answers our research question.
    """)


@app.cell
def _(df_model):
    # Define the blood work and basic-info inputs available without an echocardiogram.
    labs_features = ["serum_creatinine", "serum_sodium", "creatinine_phosphokinase", "platelets", "anaemia", "age", "sex"]
    # Add ejection fraction for the comparison set.
    echo_features = labs_features + ["ejection_fraction"]
    # Separate the outcome from the widest predictor set before splitting.
    y = df_model["DEATH_EVENT"]
    X_all = df_model[echo_features]
    return X_all, echo_features, labs_features, y


@app.cell
def _(X_all, echo_features, labs_features, y):
    from sklearn.model_selection import train_test_split

    # Split once so both feature sets contain the exact same patients.
    # Stratification preserves the roughly 32% death rate in both sets.
    # A fixed random state makes the split reproducible for the whole team.
    X_train_all, X_test_all, y_train, y_test = train_test_split(
        X_all, y, test_size=0.25, stratify=y, random_state=42
    )
    X_train_labs = X_train_all[labs_features]
    X_test_labs = X_test_all[labs_features]
    X_train_echo = X_train_all[echo_features]
    X_test_echo = X_test_all[echo_features]
    return X_train_labs, X_test_labs, X_train_echo, X_test_echo, y_train, y_test


@app.cell
def _(mo, pd, y_test, y_train):
    # Compare patient counts and outcome rates to confirm the stratified split.
    split_summary = pd.DataFrame(
        {
            "Patients": [len(y_train), len(y_test)],
            "Death rate (%)": [round(100 * y_train.mean(), 1), round(100 * y_test.mean(), 1)],
        },
        index=["Training", "Test"],
    )
    mo.ui.table(split_summary.reset_index(names="Set"), pagination=False)


@app.cell
def _(mo):
    mo.md("""
    ## Model Training
    """)


@app.cell
def _(mo):
    mo.md("""
    **How we evaluate a model**

    - **Confusion matrix:** counts of correct and incorrect predictions.
    - **Accuracy:** the share of all predictions that were correct.
    - **Sensitivity (recall for `DEATH_EVENT = 1`):** of patients who died, how many the model caught.
    - **Specificity:** of patients who survived, how many the model correctly cleared.
    - **ROC curve and AUROC:** how well the model ranks high-risk patients above low-risk patients across all thresholds. An AUROC of 0.5 is like a coin flip; 1.0 is perfect.

    For a mortality screen, missing a death (a false negative) is worse than a false alarm, so sensitivity matters most.
    """)


@app.cell
def _(plt):
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    def evaluate_model(name, model, X_train, X_test, y_train, y_test, threshold=0.5):
        # Scale predictors within the pipeline to avoid fitting the scaler on test data.
        # Scaling helps Logistic Regression and KNN and is harmless for tree models.
        fitted_pipeline = Pipeline([("scaler", StandardScaler()), ("model", model)])
        fitted_pipeline.fit(X_train, y_train)

        # Convert death probabilities into labels at the requested threshold.
        probabilities = fitted_pipeline.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= threshold).astype(int)

        # Count each outcome and calculate threshold-based and ranking metrics.
        matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
        tn, fp, fn, tp = matrix.ravel()
        accuracy = accuracy_score(y_test, predictions)
        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        auroc = roc_auc_score(y_test, probabilities)

        # Show the confusion matrix and the full-threshold ROC curve together.
        figure, (matrix_ax, roc_ax) = plt.subplots(1, 2, figsize=(11, 4))
        matrix_ax.imshow(matrix, cmap="Blues")
        matrix_ax.set_xticks([0, 1], labels=["Survived (0)", "Died (1)"])
        matrix_ax.set_yticks([0, 1], labels=["Survived (0)", "Died (1)"])
        matrix_ax.set_xlabel("Predicted")
        matrix_ax.set_ylabel("Actual")
        matrix_ax.set_title("Confusion matrix")
        for row in range(2):
            for col in range(2):
                cell_color = "white" if matrix[row, col] > matrix.max() / 2 else "black"
                matrix_ax.text(col, row, matrix[row, col], ha="center", va="center", color=cell_color)
        roc_ax.plot(fpr, tpr, label=f"AUROC = {auroc:.3f}")
        roc_ax.plot([0, 1], [0, 1], "--", color="gray", label="Coin flip (0.5)")
        roc_ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
        roc_ax.legend()
        figure.suptitle(name)
        figure.tight_layout()

        return {
            "name": name,
            "pipeline": fitted_pipeline,
            "confusion_matrix": matrix,
            "accuracy": accuracy,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "fpr": fpr,
            "tpr": tpr,
            "auroc": auroc,
            "figure": figure,
        }

    return GradientBoostingClassifier, LogisticRegression, RandomForestClassifier, evaluate_model


@app.cell
def _(LogisticRegression, X_test_labs, X_train_labs, evaluate_model, mo, pd, y_test, y_train):
    lr_labs = evaluate_model(
        "Logistic Regression (labs only)",
        LogisticRegression(max_iter=1000),
        X_train_labs,
        X_test_labs,
        y_train,
        y_test,
    )
    lr_labs_metrics = pd.DataFrame(
        [{metric: round(lr_labs[metric], 3) for metric in ("accuracy", "sensitivity", "specificity", "auroc")}]
    )
    mo.vstack([lr_labs["figure"], lr_labs_metrics])
    return (lr_labs,)


@app.cell
def _(LogisticRegression, X_test_echo, X_train_echo, evaluate_model, mo, pd, y_test, y_train):
    lr_echo = evaluate_model(
        "Logistic Regression (with echo)",
        LogisticRegression(max_iter=1000),
        X_train_echo, X_test_echo, y_train, y_test,
    )
    lr_echo_metrics = pd.DataFrame(
        [{metric: round(lr_echo[metric], 3) for metric in ("accuracy", "sensitivity", "specificity", "auroc")}]
    )
    mo.vstack([lr_echo["figure"], lr_echo_metrics])
    return (lr_echo,)


@app.cell
def _(mo):
    mo.md("""
    **Random Forest** combines votes from many decision trees. This can capture non-linear patterns and interactions between patient features.
    """)


@app.cell
def _(RandomForestClassifier, X_test_labs, X_train_labs, evaluate_model, mo, pd, y_test, y_train):
    rf_labs = evaluate_model(
        "Random Forest (labs only)",
        RandomForestClassifier(n_estimators=300, random_state=42),
        X_train_labs, X_test_labs, y_train, y_test,
    )
    rf_labs_metrics = pd.DataFrame(
        [{metric: round(rf_labs[metric], 3) for metric in ("accuracy", "sensitivity", "specificity", "auroc")}]
    )
    mo.vstack([rf_labs["figure"], rf_labs_metrics])
    return (rf_labs,)


@app.cell
def _(RandomForestClassifier, X_test_echo, X_train_echo, evaluate_model, mo, pd, y_test, y_train):
    rf_echo = evaluate_model(
        "Random Forest (with echo)",
        RandomForestClassifier(n_estimators=300, random_state=42),
        X_train_echo, X_test_echo, y_train, y_test,
    )
    rf_echo_metrics = pd.DataFrame(
        [{metric: round(rf_echo[metric], 3) for metric in ("accuracy", "sensitivity", "specificity", "auroc")}]
    )
    mo.vstack([rf_echo["figure"], rf_echo_metrics])
    return (rf_echo,)


@app.cell
def _(mo):
    mo.md("""
    **Gradient Boosting** builds trees one after another, with each new tree correcting mistakes made by the earlier trees.
    """)


@app.cell
def _(GradientBoostingClassifier, X_test_labs, X_train_labs, evaluate_model, mo, pd, y_test, y_train):
    gb_labs = evaluate_model(
        "Gradient Boosting (labs only)",
        GradientBoostingClassifier(random_state=42),
        X_train_labs, X_test_labs, y_train, y_test,
    )
    gb_labs_metrics = pd.DataFrame(
        [{metric: round(gb_labs[metric], 3) for metric in ("accuracy", "sensitivity", "specificity", "auroc")}]
    )
    mo.vstack([gb_labs["figure"], gb_labs_metrics])
    return (gb_labs,)


@app.cell
def _(GradientBoostingClassifier, X_test_echo, X_train_echo, evaluate_model, mo, pd, y_test, y_train):
    gb_echo = evaluate_model(
        "Gradient Boosting (with echo)",
        GradientBoostingClassifier(random_state=42),
        X_train_echo, X_test_echo, y_train, y_test,
    )
    gb_echo_metrics = pd.DataFrame(
        [{metric: round(gb_echo[metric], 3) for metric in ("accuracy", "sensitivity", "specificity", "auroc")}]
    )
    mo.vstack([gb_echo["figure"], gb_echo_metrics])
    return (gb_echo,)


@app.cell
def _(mo):
    mo.md("""
    ## Model Evaluation
    """)


@app.cell
def _(gb_echo, gb_labs, lr_echo, lr_labs, mo, pd, rf_echo, rf_labs):
    # One table makes it easier to compare all models and feature sets side by side.
    model_results = [
        (lr_labs, "Logistic Regression", "Labs only"),
        (lr_echo, "Logistic Regression", "With echo"),
        (rf_labs, "Random Forest", "Labs only"),
        (rf_echo, "Random Forest", "With echo"),
        (gb_labs, "Gradient Boosting", "Labs only"),
        (gb_echo, "Gradient Boosting", "With echo"),
    ]
    evaluation_summary = pd.DataFrame([
        {
            "Model": model_name,
            "Feature set": feature_set,
            "AUROC": result["auroc"],
            "Sensitivity": result["sensitivity"],
            "Specificity": result["specificity"],
            "Accuracy": result["accuracy"],
        }
        for result, model_name, feature_set in model_results
    ])
    evaluation_summary = evaluation_summary.round(3).sort_values("AUROC", ascending=False).reset_index(drop=True)
    mo.ui.table(evaluation_summary, pagination=False)
    return (evaluation_summary,)


@app.cell
def _(mo):
    mo.md("""
    ## Model Comparison
    """)


@app.cell
def _(mo):
    mo.md("""
    The test set has only 75 patients, including 24 deaths, so one train/test split can be lucky or unlucky. Five-fold stratified cross-validation divides all 299 patients into five groups, trains on four and tests on one, then rotates through all five groups and averages the scores. This helps us judge whether the model ranking and the difference between echo and labs-only results are consistent or may reflect noise from one split.
    """)


@app.cell
def _(GradientBoostingClassifier, LogisticRegression, RandomForestClassifier, X_all, echo_features, labs_features, mo, pd, y):
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import Pipeline as CVPipeline
    from sklearn.preprocessing import StandardScaler as CVStandardScaler

    # Reuse the same shuffled, stratified folds for a fair comparison across models.
    cv_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_models = [
        ("Logistic Regression", LogisticRegression(max_iter=1000)),
        ("Random Forest", RandomForestClassifier(n_estimators=300, random_state=42)),
        ("Gradient Boosting", GradientBoostingClassifier(random_state=42)),
    ]
    cv_feature_sets = [("Labs only", labs_features), ("With echo", echo_features)]
    cv_rows = []
    for cv_model_name, cv_estimator in cv_models:
        for cv_set_name, cv_features in cv_feature_sets:
            # Fit scaling inside each fold so its test group does not influence training.
            cv_pipeline = CVPipeline([("scaler", CVStandardScaler()), ("model", cv_estimator)])
            cv_scores = cross_val_score(
                cv_pipeline, X_all[cv_features], y, cv=cv_folds, scoring="roc_auc"
            )
            cv_rows.append({
                "Model": cv_model_name,
                "Feature set": cv_set_name,
                "CV AUROC mean": round(cv_scores.mean(), 3),
                "CV AUROC std": round(cv_scores.std(), 3),
            })
    cv_summary = pd.DataFrame(cv_rows).sort_values("CV AUROC mean", ascending=False).reset_index(drop=True)
    mo.ui.table(cv_summary, pagination=False)
    return (cv_summary,)


@app.cell
def _(cv_summary, mo, pd):
    # The echo-minus-labs AUROC gap directly addresses the research question.
    ef_gap_rows = []
    for ef_model_name in ("Logistic Regression", "Random Forest", "Gradient Boosting"):
        ef_model_scores = cv_summary.loc[cv_summary["Model"] == ef_model_name].set_index("Feature set")
        ef_labs_score = ef_model_scores.loc["Labs only", "CV AUROC mean"]
        ef_echo_score = ef_model_scores.loc["With echo", "CV AUROC mean"]
        ef_gap_rows.append({
            "Model": ef_model_name,
            "Labs-only CV AUROC": ef_labs_score,
            "With-echo CV AUROC": ef_echo_score,
            "EF gap (echo minus labs)": round(ef_echo_score - ef_labs_score, 3),
        })
    ef_gap_summary = pd.DataFrame(ef_gap_rows).round(3)
    mo.ui.table(ef_gap_summary, pagination=False)
    return (ef_gap_summary,)


@app.cell
def _(mo):
    mo.md("""
    ## Threshold Selection
    """)


@app.cell
def _(mo):
    mo.md("""
    ## Classifying a New Patient
    """)


@app.cell
def _(mo):
    mo.md("""
    We demonstrate each fitted model on a hypothetical new patient who was not in the dataset. Labs-only models ignore ejection fraction, while the echo models use it.
    """)


@app.cell
def _(pd):
    # These are realistic but made-up values for a higher-risk patient.
    new_patient = pd.DataFrame([{
        "age": 65,
        "anaemia": 1,
        "creatinine_phosphokinase": 250,
        "platelets": 250000,
        "serum_creatinine": 1.8,
        "serum_sodium": 132,
        "sex": 1,
        "ejection_fraction": 30,
    }])
    return (new_patient,)


@app.cell
def _(echo_features, gb_echo, gb_labs, labs_features, lr_echo, lr_labs, mo, new_patient, pd, rf_echo, rf_labs):
    # Each pipeline receives the same feature columns and order used to fit it.
    # Labs-only models exclude ejection fraction; echo models include it.
    patient_model_results = [
        (lr_labs, "Logistic Regression", "Labs only", labs_features),
        (lr_echo, "Logistic Regression", "With echo", echo_features),
        (rf_labs, "Random Forest", "Labs only", labs_features),
        (rf_echo, "Random Forest", "With echo", echo_features),
        (gb_labs, "Gradient Boosting", "Labs only", labs_features),
        (gb_echo, "Gradient Boosting", "With echo", echo_features),
    ]
    patient_rows = []
    for result, model_name, feature_set, features in patient_model_results:
        probability = result["pipeline"].predict_proba(new_patient[features])[0, 1]
        patient_rows.append({
            "Model": model_name,
            "Feature set": feature_set,
            "Probability of death": round(float(probability), 3),
            "Prediction at 0.5 threshold": "Died" if probability >= 0.5 else "Survived",
        })
    new_patient_predictions = pd.DataFrame(patient_rows)
    mo.ui.table(new_patient_predictions, pagination=False)
    return (new_patient_predictions,)


@app.cell
def _(mo):
    mo.md("""
    ## Conclusion
    """)


if __name__ == "__main__":
    app.run()
