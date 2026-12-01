# Early Prediction of At-Risk Students (OULAD)

A machine learning project that predicts, early in a course, which students are likely to **fail or withdraw**, using the [Open University Learning Analytics Dataset (OULAD)](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset). Only the **first 60 days** of student activity are used, so teachers can step in while there is still time to help.

---

## Project Goal

Identify at-risk students early so that universities can offer timely support.

- **Task:** Binary classification
- **Target (`at_risk`):** `1` if `final_result` is **Fail** or **Withdrawn**, otherwise `0` (Pass / Distinction)
- **Prediction cut-off:** 60 days from the start of the course

---

## Dataset

OULAD contains anonymised data about students, courses and their interaction with the Virtual Learning Environment (VLE).

| File | Rows | Description |
|------|------|-------------|
| `studentInfo` | 32,593 | Demographics and final result |
| `studentRegistration` | 32,593 | Registration dates |
| `studentAssessment` | 173,912 | Student assessment submissions and scores |
| `assessments` | 206 | Assessment details |
| `courses` | 22 | Course modules and presentations |
| `vle` | 6,364 | VLE materials |
| `studentVle` | - | Click activity (only the first 60 days are used, ~4.5M records) |

**Class balance:** 52.8% at-risk (17,208) vs 47.2% not at-risk (15,385).

Dataset link: https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset

---

## Features (17 input features)

| Group | Features |
|-------|----------|
| Demographic / Background | `gender`, `region`, `highest_education`, `imd_band`, `age_band`, `disability` |
| Course | `code_module`, `code_presentation`, `studied_credits`, `num_of_prev_attempts`, `date_registration` |
| VLE activity (first 60 days) | `total_clicks`, `active_days`, `n_sites`, `clicks_last_14d` |
| Assessments (first 60 days) | `n_submitted`, `mean_score` |

---

## Methodology

1. **Data loading and exploration:** missing values, duplicates, data types, class distribution, plots.
2. **Feature engineering:** aggregate VLE clicks and assessment scores from the first 60 days per student.
3. **Preprocessing pipeline:**
   - Numeric: median imputation + `StandardScaler`
   - Categorical: imputation + `OneHotEncoder`
4. **Train/test split:** `GroupShuffleSplit` by student, so no student appears in both sets (22,842 train / 9,751 test).
5. **Models trained:**
   - Baseline (Dummy)
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - Extra Trees
6. **Hyperparameter tuning:** `RandomizedSearchCV` on Random Forest with `GroupKFold` (3 folds), scored on F1.
7. **Evaluation:** Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, PR-AUC, confusion matrix, ROC and PR curves.
8. **Interpretation:** permutation feature importance and error analysis.
9. **Cut-off sensitivity:** compare predictions at 30, 60 and 90 days.

---

## Results

### Model comparison (test set)

| Model | Version | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|---------|----------|-----------|--------|----|---------|
| **Random Forest** | **Tuned** | **0.8047** | **0.8699** | 0.7426 | **0.8013** | **0.8826** |
| Random Forest | Default | 0.7995 | 0.8457 | 0.7604 | 0.8008 | 0.8810 |
| Extra Trees | Default | 0.7887 | 0.8283 | 0.7587 | 0.7920 | 0.8701 |
| Logistic Regression | Default | 0.7816 | 0.8207 | 0.7521 | 0.7849 | 0.8610 |
| Decision Tree | Default | 0.7296 | 0.7426 | 0.7496 | 0.7461 | 0.7283 |
| Baseline | Default | 0.5300 | 0.5300 | 1.0000 | 0.6928 | 0.5000 |

**Best model:** Random Forest (Tuned), with `n_estimators=150`, `min_samples_leaf=5`, `max_features=0.5`, `max_depth=None`. Its best cross-validation F1 was 0.8015.

### Top 10 important features

| Rank | Feature | Importance |
|------|---------|-----------|
| 1 | `mean_score` | 0.0763 |
| 2 | `clicks_last_14d` | 0.0509 |
| 3 | `n_submitted` | 0.0313 |
| 4 | `code_module` | 0.0239 |
| 5 | `highest_education` | 0.0088 |
| 6 | `studied_credits` | 0.0046 |
| 7 | `date_registration` | 0.0031 |
| 8 | `imd_band` | 0.0030 |
| 9 | `num_of_prev_attempts` | 0.0024 |
| 10 | `code_presentation` | 0.0023 |

Assessment performance and recent VLE activity are the strongest early signals.

### Error analysis

- Total errors: 1,904 out of 9,751 test students (error rate 19.53%)
- False negatives (at-risk students missed): 1,330

### Cut-off day sensitivity

| Cut-off (days) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|----------------|----------|-----------|--------|----|---------|
| 30 | 0.7553 | 0.8098 | 0.7036 | 0.7530 | 0.8402 |
| 60 | 0.8000 | 0.8639 | 0.7392 | 0.7967 | 0.8842 |
| 90 | 0.8215 | 0.8843 | 0.7630 | 0.8192 | 0.9074 |

More data gives better predictions, but even at 30 days the model reaches an F1 of about 0.75, which is useful for early intervention.

---

## Project Structure

```
.
├── Student_Academic_Performance_Prediction_Using_Machine_Learning_.ipynb
├── README.md
└── OULAD_Results/                  # generated by the notebook
    ├── modelling_dataset.csv
    ├── model_comparison.csv
    ├── feature_importance.csv
    ├── error_analysis.csv
    ├── cutoff_comparison.csv
    └── figures/                    # all saved plots (PNG)
```

The notebook also packs everything into `OULAD_ML_Project_Results.zip`.

---

## How to Run

1. Download the dataset zip (`open+university+learning+analytics+dataset.zip`) from the link above.
2. Open the notebook in **Google Colab** or Jupyter and place the zip in the working directory (the notebook expects `/content/` on Colab).
3. Install requirements:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn
   ```

4. Run all cells. Results and figures are saved to `OULAD_Results/`.

**Environment used:** Python 3.13, pandas 2.2.3, NumPy 2.4.6, scikit-learn 1.6.1, random seed 42.

---

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

---

## Key Takeaways

- A tuned Random Forest predicts at-risk students with about **80% accuracy** and **0.88 ROC-AUC** using only the first 60 days of data.
- Early academic performance and recent online activity matter far more than demographics.
- Missing some at-risk students (false negatives) is the main weakness, so future work could focus on improving recall.

---

## Future Work

- Optimise the decision threshold to improve recall
- Try gradient boosting models (XGBoost, LightGBM)
- Add more engineered features (weekly activity trends, assessment deadlines)
- Build a simple dashboard for teachers
