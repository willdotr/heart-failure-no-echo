# Can a Blood Panel Stand in for an Echocardiogram?
 
**CAI5735 Final Project**
**Group members:** Cristobal Gonzalez, Edgar Ocasio-Arce, Willie Robinson
 
| | |
|---|---|
| Interactive app | https://willdotr.github.io/heart-failure-no-echo/ |
| Video walkthrough | **paste YouTube link when ready** |
| Repository | https://github.com/willdotr/heart-failure-no-echo |
 
## Research question
 
How accurately can routine blood work and basic patient info (serum creatinine, serum sodium, CPK, platelets, anaemia, age, sex) predict death in heart failure patients when ejection fraction isn't available?
 
Ejection fraction (EF) needs an echocardiogram, which many rural and low-resource clinics don't have. Almost every clinic can run a basic blood panel. If labs alone can flag high-risk patients, a clinic can decide who to refer for echo and close follow-up first.
 
## Key findings
 
- Labs-only Logistic Regression reached a 5-fold cross-validated AUROC of **0.733 ± 0.076**. With ejection fraction added, it reached 0.782.
- Losing the echo costs about **0.05 AUROC** across all three model types.
- We chose a decision threshold of **0.20** using training data only. On the untouched test set (75 patients, 24 deaths) it caught 22 of 24 deaths (sensitivity 0.917). It cleared 23 patients, and 91% of them survived.
- The cost is many false alarms (30 of 51 survivors flagged), so the model works best as a **rule-out screen**, not a final verdict.
- Labs are a usable fallback, not a full replacement for an echocardiogram.
## Dataset
 
Heart Failure Clinical Records: 299 patients, 13 columns, no missing values. Patients were treated at the Faisalabad Institute of Cardiology and Allied Hospital, Faisalabad, Pakistan, in 2015. 96 patients (32%) died during follow-up (`DEATH_EVENT = 1`).
 
Source: Chicco, D. & Jurman, G. (2020). *Heart Failure Clinical Records* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5Z89R
 
**We dropped the `time` column.** It is the follow-up length, and patients who died have short follow-up because they died. Keeping it leaks the outcome into the predictors and inflates performance.
 
## Method (short version)
 
1. Drop `time`, define two feature sets (labs only, and labs + ejection fraction), and make a 75/25 stratified train/test split.
2. Train Logistic Regression, Random Forest, and Gradient Boosting on both feature sets, each in a pipeline with standard scaling.
3. Evaluate on the test set: confusion matrix, accuracy, sensitivity, specificity, ROC curve, AUROC.
4. Check with 5-fold cross-validation because the test set is small.
5. Pick the best labs-only model (Logistic Regression, one-standard-error rule).
6. Choose the threshold on training data only, favoring sensitivity because a missed death is worse than a false alarm.
## Repository contents
 
```
heart_failure_analysis.py   Marimo notebook (full analysis, writes results JSON)
index.html                  Interactive app (reads results/model_results.json)
results/model_results.json  Results exported by the notebook
data/                       Dataset CSV and description
requirements.txt            Python packages for the notebook
```
 
## How to run the notebook
 
Run these from the repository root, because the notebook loads `data/heart_failure_clinical_records_dataset.csv` with a relative path.
 
```bash
git clone https://github.com/willdotr/heart-failure-no-echo.git
cd heart-failure-no-echo
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
marimo edit heart_failure_analysis.py     # editable notebook
# or: marimo run heart_failure_analysis.py   # read-only app view
```
 
The last notebook cell re-exports `results/model_results.json`.
 
## How to view the app locally
 
```bash
python -m http.server
```
 
Then open http://localhost:8000. (If you try opening `index.html` directly from disk it won't work. Because the browser blocks loading the JSON file.)
 
## Limitations
 
Only 299 patients from one hospital system in 2015. The test set is small (75 patients, 24 deaths). Some values look like filled-in averages (for example, a repeated platelet count of 263358.03). There is no external validation on patients from another hospital. The app is for coursework only and is **not for clinical use**.
 
