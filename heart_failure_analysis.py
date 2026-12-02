import marimo

__generated_with = "0.26.0"
app = marimo.App()


@app.cell
def _(mo):
    mo.md("""
    # CAI 5735 Final Project – Predicting Heart Failure Mortality Without an Echocardiogram

    Group members: Cristobal Gonzalez, Edgar Ocasio-Arce, Willie Robinson

    GitHub repository: https://github.com/willdotr/heart-failure-no-echo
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
    return (
        X_test_echo,
        X_test_labs,
        X_train_echo,
        X_train_labs,
        y_test,
        y_train,
    )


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

    return (
        GradientBoostingClassifier,
        LogisticRegression,
        RandomForestClassifier,
        evaluate_model,
    )


@app.cell
def _(
    LogisticRegression,
    X_test_labs,
    X_train_labs,
    evaluate_model,
    mo,
    pd,
    y_test,
    y_train,
):
    # Logistic Regression: a simple, interpretable baseline that models death probability as a weighted sum of the predictors.
    # Fit it on the labs-only features (no ejection fraction) and show its confusion matrix, ROC curve, and metrics on the test set.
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
def _(
    LogisticRegression,
    X_test_echo,
    X_train_echo,
    evaluate_model,
    mo,
    pd,
    y_test,
    y_train,
):
    # Same Logistic Regression, but with ejection fraction added, so we can measure what the echo is worth.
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
def _(
    RandomForestClassifier,
    X_test_labs,
    X_train_labs,
    evaluate_model,
    mo,
    pd,
    y_test,
    y_train,
):
    # Fit Random Forest on labs only and evaluate it on the test set with the same function, so models compare fairly.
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
def _(
    RandomForestClassifier,
    X_test_echo,
    X_train_echo,
    evaluate_model,
    mo,
    pd,
    y_test,
    y_train,
):
    # Fit Random Forest with ejection fraction added to measure the echo gap for this model type.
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
def _(
    GradientBoostingClassifier,
    X_test_labs,
    X_train_labs,
    evaluate_model,
    mo,
    pd,
    y_test,
    y_train,
):
    # Fit Gradient Boosting on labs only and evaluate it on the test set with the same function.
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
def _(
    GradientBoostingClassifier,
    X_test_echo,
    X_train_echo,
    evaluate_model,
    mo,
    pd,
    y_test,
    y_train,
):
    # Fit Gradient Boosting with ejection fraction added to measure the echo gap for this model type.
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
def _(
    GradientBoostingClassifier,
    LogisticRegression,
    RandomForestClassifier,
    X_all,
    echo_features,
    labs_features,
    mo,
    pd,
    y,
):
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
    ### Best model choice

    Random Forest (labs only) won the single test split (AUROC 0.783), but five-fold cross-validation showed that was partly luck (0.723 ± 0.098). Labs-only Logistic Regression had the best cross-validated AUROC among labs-only models (0.733 ± 0.076), with less variability. The 0.010 difference is well within one standard error (about 0.03–0.04), so we apply the one-standard-error rule and choose the simpler, more interpretable model: Logistic Regression (labs only). With-echo Random Forest (0.785) and Logistic Regression (0.782) are effectively tied as the overall best, and echo adds about 0.05 AUROC across all three model types.
    """)


@app.cell
def _(mo):
    mo.md("""
    ## Threshold Selection
    """)


@app.cell
def _(mo):
    mo.md("""
    At the default 0.5 threshold, labs-only Logistic Regression caught only 7 of 24 deaths (sensitivity 0.292). For a mortality screen, missing a death is worse than a false alarm, so we lower the threshold. To avoid tuning on the test set, we choose the threshold using cross-validated predictions on the **training set only**, then report final performance on the untouched test set. Our rule is to use the highest threshold that reaches at least 0.80 sensitivity in training cross-validation.
    """)


@app.cell
def _(LogisticRegression, X_train_labs, mo, pd, plt, y_train):
    from sklearn.model_selection import StratifiedKFold as ThresholdStratifiedKFold
    from sklearn.model_selection import cross_val_predict
    from sklearn.pipeline import Pipeline as ThresholdPipeline
    from sklearn.preprocessing import StandardScaler as ThresholdStandardScaler

    # Generate out-of-fold probabilities from training patients only; each patient
    # is scored by a model that was not trained on that patient's record.
    threshold_folds = ThresholdStratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    threshold_pipeline = ThresholdPipeline([
        ("scaler", ThresholdStandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    training_probabilities = cross_val_predict(
        threshold_pipeline, X_train_labs, y_train,
        cv=threshold_folds, method="predict_proba",
    )[:, 1]

    # Scan fixed candidate thresholds and compare detection with false alarms.
    threshold_rows = []
    for candidate_threshold in (step / 100 for step in range(10, 71, 5)):
        candidate_predictions = training_probabilities >= candidate_threshold
        threshold_rows.append({
            "Threshold": round(candidate_threshold, 2),
            "Sensitivity": ((candidate_predictions) & (y_train.to_numpy() == 1)).sum() / (y_train == 1).sum(),
            "Specificity": ((~candidate_predictions) & (y_train.to_numpy() == 0)).sum() / (y_train == 0).sum(),
        })
    threshold_table = pd.DataFrame(threshold_rows)
    # Take the highest candidate that meets the predeclared sensitivity target.
    chosen_threshold = round(float(threshold_table.loc[threshold_table["Sensitivity"] >= 0.80, "Threshold"].max()), 2)

    threshold_figure, threshold_ax = plt.subplots(figsize=(7, 4))
    threshold_ax.plot(threshold_table["Threshold"], threshold_table["Sensitivity"], marker="o", label="Sensitivity")
    threshold_ax.plot(threshold_table["Threshold"], threshold_table["Specificity"], marker="o", label="Specificity")
    threshold_ax.axvline(chosen_threshold, linestyle="--", color="black", label=f"Chosen: {chosen_threshold:.2f}")
    threshold_ax.set(xlabel="Probability threshold", ylabel="Rate", ylim=(0, 1), title="Training cross-validation threshold selection")
    threshold_ax.legend()
    threshold_figure.tight_layout()
    mo.vstack([mo.ui.table(threshold_table.round(3), pagination=False), threshold_figure])
    return chosen_threshold, threshold_table


@app.cell
def _(
    LogisticRegression,
    X_test_labs,
    X_train_labs,
    chosen_threshold,
    evaluate_model,
    lr_labs,
    mo,
    pd,
    y_test,
    y_train,
):
    # Refit on the full training set and evaluate once on the untouched test set.
    lr_labs_final = evaluate_model(
        "Logistic Regression (labs only, selected threshold)",
        LogisticRegression(max_iter=1000),
        X_train_labs, X_test_labs, y_train, y_test,
        threshold=chosen_threshold,
    )
    threshold_comparison = pd.DataFrame([
        {
            "Threshold": threshold_value,
            "Accuracy": result["accuracy"],
            "Sensitivity": result["sensitivity"],
            "Specificity": result["specificity"],
            "AUROC": result["auroc"],
        }
        for threshold_value, result in ((0.5, lr_labs), (chosen_threshold, lr_labs_final))
    ], index=["Default", "Selected"]).round(3)
    mo.vstack([lr_labs_final["figure"], threshold_comparison])
    return lr_labs_final, threshold_comparison


@app.cell
def _(lr_labs_final, mo, pd, y_test):
    # Count who would receive follow-up and how reliable a negative screen is.
    rule_out_matrix = lr_labs_final["confusion_matrix"]
    rule_out_tn, rule_out_fp, rule_out_fn, rule_out_tp = rule_out_matrix.ravel()
    rule_out_flagged = int(rule_out_fp + rule_out_tp)
    rule_out_cleared = int(rule_out_tn + rule_out_fn)
    rule_out_npv = rule_out_tn / rule_out_cleared
    rule_out_summary = pd.DataFrame([{
        "Test patients": len(y_test),
        "Flagged": rule_out_flagged,
        "Cleared": rule_out_cleared,
        "Negative predictive value": round(rule_out_npv, 3),
    }])
    mo.ui.table(rule_out_summary, pagination=False)
    return (rule_out_summary,)


@app.cell
def _(chosen_threshold, lr_labs_final, mo, rule_out_summary):
    rule_out_npv_display = rule_out_summary.loc[0, "Negative predictive value"]
    mo.md(f"""
    At the selected threshold of {chosen_threshold:.2f}, the model catches most deaths (test sensitivity {lr_labs_final['sensitivity']:.3f}) at the cost of many false alarms (test specificity {lr_labs_final['specificity']:.3f}). It therefore works best as a rule-out tool: among patients it clears, the share who survived is {rule_out_npv_display:.3f} (negative predictive value). Scarce echocardiogram and follow-up resources can be focused on flagged patients.

    We set the rule of at least 0.80 sensitivity using training data before viewing test results and did not change it afterward, to avoid tuning on the test set.
    """)


@app.cell
def _(chosen_threshold, labs_features, lr_labs_final, mo, new_patient, pd):
    # The fitted model gives one risk probability; the decision changes with the threshold.
    final_patient_probability = float(lr_labs_final["pipeline"].predict_proba(new_patient[labs_features])[0, 1])
    final_patient_prediction = pd.DataFrame([{
        "Probability of death": round(final_patient_probability, 3),
        "Prediction at 0.5": "Died" if final_patient_probability >= 0.5 else "Survived",
        f"Prediction at {chosen_threshold:.2f}": "Died" if final_patient_probability >= chosen_threshold else "Survived",
    }])
    mo.ui.table(final_patient_prediction, pagination=False)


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
def _(
    echo_features,
    gb_echo,
    gb_labs,
    labs_features,
    lr_echo,
    lr_labs,
    mo,
    new_patient,
    pd,
    rf_echo,
    rf_labs,
):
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


@app.cell
def _(pd):
    # This made-up, moderate-risk patient is designed to show how lowering the threshold changes a decision.
    moderate_patient = pd.DataFrame([{
        "age": 65,
        "anaemia": 1,
        "creatinine_phosphokinase": 250,
        "platelets": 250000,
        "serum_creatinine": 1.3,
        "serum_sodium": 136,
        "sex": 1,
        "ejection_fraction": 40,
    }])
    return (moderate_patient,)


@app.cell
def _(
    chosen_threshold,
    labs_features,
    lr_labs_final,
    mo,
    moderate_patient,
    pd,
):
    # Score the moderate-risk patient with the final labs-only model, then compare the 0.5 and selected-threshold decisions.
    moderate_probability = float(lr_labs_final["pipeline"].predict_proba(moderate_patient[labs_features])[0, 1])
    moderate_patient_prediction = pd.DataFrame([{
        "Probability of death": round(moderate_probability, 3),
        "Prediction at 0.5": "Died" if moderate_probability >= 0.5 else "Survived",
        f"Prediction at {chosen_threshold:.2f}": "Died" if moderate_probability >= chosen_threshold else "Survived",
    }])
    mo.ui.table(moderate_patient_prediction, pagination=False)
    return (moderate_patient_prediction,)


@app.cell
def _(chosen_threshold, mo, moderate_patient_prediction, threshold_comparison):
    moderate_display_probability = moderate_patient_prediction.loc[0, "Probability of death"]
    moderate_default_threshold = threshold_comparison.loc["Default", "Threshold"]
    mo.md(f"""
    This patient's predicted death probability is {moderate_display_probability:.3f}. The default {moderate_default_threshold:.3f} threshold would clear this patient, while our selected {chosen_threshold:.3f} threshold flags them. This is exactly the type of patient the lower threshold is designed to catch.
    """)


@app.cell
def _(mo):
    mo.md("""
    ## Conclusion
    """)


@app.cell
def _(
    chosen_threshold,
    cv_summary,
    ef_gap_summary,
    lr_labs,
    lr_labs_final,
    mo,
    y,
    y_test,
):
    conclusion_labs_cv = cv_summary.loc[
        (cv_summary["Model"] == "Logistic Regression") & (cv_summary["Feature set"] == "Labs only")
    ].iloc[0]
    conclusion_ef_gaps = ef_gap_summary["EF gap (echo minus labs)"]
    mo.md(f"""
    **Research question:** How accurately can routine blood work and basic patient info (serum creatinine, serum sodium, CPK, platelets, anaemia, age, sex) predict death in heart failure patients when ejection fraction isn't available?

    Labs-only models predict mortality well above chance: Logistic Regression's five-fold CV AUROC was {conclusion_labs_cv['CV AUROC mean']:.3f} ± {conclusion_labs_cv['CV AUROC std']:.3f}. Adding ejection fraction improved CV AUROC by {conclusion_ef_gaps.iloc[0]:.3f}, {conclusion_ef_gaps.iloc[1]:.3f}, and {conclusion_ef_gaps.iloc[2]:.3f} for Logistic Regression, Random Forest, and Gradient Boosting, respectively—about {conclusion_ef_gaps.mean():.3f} on average. Labs are a usable fallback, not a full replacement for an echocardiogram.

    We chose labs-only Logistic Regression because it had the best labs-only CV AUROC, lower variability, and is interpretable. The small CV difference from Random Forest falls within one standard error, supporting the simpler model under the one-standard-error rule. At the default threshold its test sensitivity was {lr_labs['sensitivity']:.3f}; at the training-selected threshold of {chosen_threshold:.2f}, test sensitivity was {lr_labs_final['sensitivity']:.3f} and specificity was {lr_labs_final['specificity']:.3f}. The lower threshold supports a rule-out screen that directs follow-up toward flagged patients.

    **Limitations:** Only {len(y)} patients from one region in 2015; a small test set of {len(y_test)} patients with {int(y_test.sum())} deaths; some values appear to be filled-in averages; and no external validation on patients from a different hospital.
    """)


@app.cell
def _(mo):
    mo.md("""
    ## Export Results for App
    """)


@app.cell
def _(mo):
    mo.md("""
    Export the analysis results to `results/model_results.json` so the app can display them without re-running the notebook.
    """)


@app.cell
def _(
    chosen_threshold,
    cv_summary,
    echo_features,
    ef_gap_summary,
    evaluation_summary,
    gb_echo,
    gb_labs,
    labs_features,
    lr_echo,
    lr_labs,
    lr_labs_final,
    moderate_patient,
    new_patient,
    rf_echo,
    rf_labs,
    rule_out_summary,
    threshold_table,
):
    import json
    from pathlib import Path

    # Recursively convert NumPy and pandas values to JSON-safe Python types.
    # Rounding makes the exported numbers compact and consistent for the app.
    def json_ready(value):
        if isinstance(value, dict):
            return {str(key): json_ready(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_ready(item) for item in value]
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return round(value, 4)
        if hasattr(value, "tolist"):
            return json_ready(value.tolist())
        if hasattr(value, "item"):
            return json_ready(value.item())
        return value

    export_models = [lr_labs, lr_echo, rf_labs, rf_echo, gb_labs, gb_echo, lr_labs_final]
    final_scaler = lr_labs_final["pipeline"].named_steps["scaler"]
    final_logistic_regression = lr_labs_final["pipeline"].named_steps["model"]
    # Save fitted parameters so the app can reproduce the final risk score.
    export_payload = {
        "research_question": "How accurately can routine blood work and basic patient info (serum creatinine, serum sodium, CPK, platelets, anaemia, age, sex) predict death in heart failure patients when ejection fraction isn't available?",
        "test_summary": evaluation_summary.to_dict(orient="records"),
        "cv_summary": cv_summary.to_dict(orient="records"),
        "ef_gap_summary": ef_gap_summary.to_dict(orient="records"),
        "chosen_threshold": chosen_threshold,
        "threshold_table": threshold_table.to_dict(orient="records"),
        "roc_curves": [
            {"name": result["name"], "fpr": result["fpr"], "tpr": result["tpr"], "auroc": result["auroc"]}
            for result in export_models
        ],
        "confusion_matrices": [
            {"name": lr_labs["name"], "threshold": 0.5, "matrix": lr_labs["confusion_matrix"]},
            {"name": lr_labs_final["name"], "threshold": chosen_threshold, "matrix": lr_labs_final["confusion_matrix"]},
        ],
        "rule_out_summary": rule_out_summary.to_dict(orient="records"),
        "final_model": {
            "labs_features": labs_features,
            "scaler_mean": final_scaler.mean_,
            "scaler_scale": final_scaler.scale_,
            "coef": final_logistic_regression.coef_,
            "intercept": final_logistic_regression.intercept_,
        },
        "example_patients": [
            {
                "name": "Higher-risk patient",
                "values": new_patient[echo_features].to_dict(orient="records")[0],
                "probability_of_death": lr_labs_final["pipeline"].predict_proba(new_patient[labs_features])[0, 1],
            },
            {
                "name": "Moderate-risk patient",
                "values": moderate_patient[echo_features].to_dict(orient="records")[0],
                "probability_of_death": lr_labs_final["pipeline"].predict_proba(moderate_patient[labs_features])[0, 1],
            },
        ],
    }
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    results_file = results_dir / "model_results.json"
    results_file.write_text(json.dumps(json_ready(export_payload), indent=2, allow_nan=False), encoding="utf-8")
    return (results_file,)


@app.cell
def _(mo, results_file):
    import json as results_json

    # Reading the export back verifies that it is valid JSON for the app.
    exported_results = results_json.loads(results_file.read_text(encoding="utf-8"))
    mo.md("Exported top-level keys: " + ", ".join(f"`{key}`" for key in exported_results))


if __name__ == "__main__":
    app.run()
