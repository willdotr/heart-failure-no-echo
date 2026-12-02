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
                matrix_ax.text(col, row, matrix[row, col], ha="center", va="center")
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

    return (evaluate_model,)


@app.cell
def _(X_test_labs, X_train_labs, evaluate_model, mo, pd, y_test, y_train):
    from sklearn.linear_model import LogisticRegression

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
def _(mo):
    mo.md("""
    ## Model Evaluation
    """)


@app.cell
def _(mo):
    mo.md("""
    ## Model Comparison
    """)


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
    ## Conclusion
    """)


if __name__ == "__main__":
    app.run()
