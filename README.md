# Predicting Airline Satisfaction — DAM2026 exam project

**Competition:** [Kaggle Playground Series S6E10 — Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)
*(topic approved by the course instructor)*

## Task
Each row is one airline passenger: their profile (age, gender, loyal or not), their trip
(business or personal travel, class, distance, delays) and the 0–5 ratings they gave to
13 services (wifi, seat comfort, online boarding, cleanliness…).
We predict the **probability that the passenger is satisfied**.

* **Target:** `satisfaction` — True (satisfied) / False (neutral or dissatisfied). 44.4% True.
* **Metric:** **ROC AUC** on the predicted probabilities.
  In plain words: take one satisfied and one unsatisfied passenger at random — AUC is the
  chance the model ranks the satisfied one higher. 0.5 = guessing, 1.0 = perfect. It rewards
  correct *ranking*, not a 0.5 cut-off, and is not affected by class imbalance.
* **Data:** 699,635 training rows, 299,844 test rows, 21 features (synthetic data generated
  by Kaggle from the original *Airline Passenger Satisfaction* survey).

## Team and roles
| Member | Role | Owns |
|---|---|---|
| Harisson Tenu | Data, EDA & features | `notebooks/01_data_eda.ipynb`, `notebooks/04_feature_engineering.ipynb`, `src/features.py`, figures, data description |
| Emmanuel Gyamfi Kwarteng | Preprocessing, validation & model comparison | `src/preprocess.py`, `notebooks/02_preprocessing_validation.ipynb`, `notebooks/05_model_comparison.ipynb`, `notebooks/07_catboost.ipynb` |
| Eno Daniel Simeon | Modelling & submissions | `notebooks/03_baselines_submission.ipynb`, `notebooks/06_tuning_final_model.ipynb`, Kaggle submissions |

## Repository structure
```
data/            competition CSVs (train, test, sample_submission — committed for
                 convenience; the original source is the Kaggle competition page)
src/preprocess.py  shared cleaning, encoding and scaling
src/features.py    engineered features and feature removal
notebooks/
  01_data_eda.ipynb                 data description, EDA, missing values & anomalies
  02_preprocessing_validation.ipynb encoding, scaling, 5-fold CV scheme
  03_baselines_submission.ipynb     baselines, logistic regression, LightGBM, submission
  04_feature_engineering.ipynb      new and removed features, each checked on the CV folds
  05_model_comparison.ipynb         four model types on the same folds
  06_tuning_final_model.ipynb       random search, final model, submission
  07_catboost.ipynb                 CatBoost on the same folds
figures/         plots and the results table used in the report
submissions/     files uploaded to Kaggle
report/          intermediate status report slides
```

## How to run
```bash
pip install -r requirements.txt
# the CSVs are already in data/. To re-download them from Kaggle instead:
# kaggle competitions download -c playground-series-s6e10 -p data && unzip data/*.zip -d data
# run notebooks 01 → 02 → 03 → 04 → 05 → 06 → 07 from the notebooks/ folder
# (they overwrite figures/ and submissions/)
```

## Current results (5-fold stratified CV, ROC AUC)
| Model | OOF ROC AUC | Fold std |
|:--|--:|--:|
| Constant (class prior) — trivial baseline | 0.5000 | 0.0000 |
| Rule: Online boarding rating as score | 0.8404 | 0.0011 |
| Rule: Business class + Online boarding | 0.8802 | 0.0011 |
| Logistic regression (scaled, one-hot) | 0.9368 | 0.0005 |
| Logistic regression + rating yes/no columns | 0.9487 | 0.0005 |
| Random forest (untuned) | 0.9567 | 0.0005 |
| XGBoost (untuned, early stopping) | 0.9586 | 0.0006 |
| LightGBM (untuned, early stopping) | 0.9587 | 0.0007 |
| CatBoost (untuned, early stopping) | 0.9586 | 0.0007 |
| **LightGBM, tuned (final model)** | **0.9591** | 0.0006 |
| Average: tuned LightGBM + XGBoost | 0.9591 | 0.0006 |

Untuned LightGBM, XGBoost and CatBoost are effectively tied
(`notebooks/05_model_comparison.ipynb`, `notebooks/07_catboost.ipynb`).
A random search over 20 settings raises LightGBM by 0.0005, higher on all 5 folds. Averaging it
with XGBoost adds nothing, so the tuned LightGBM is the final model
(`notebooks/06_tuning_final_model.ipynb`).

### Kaggle leaderboard
Late submissions (the competition closed on 31 October 2026).

| Submission | Cross-validation | Public | Private |
|:--|--:|--:|--:|
| `submission_lgb_baseline.csv` (untuned LightGBM) | 0.95867 | 0.95830 | 0.95934 |
| `submission_lgb_tuned.csv` (final model) | 0.95914 | 0.95847 | 0.95960 |

Leaderboard scores are within 0.0007 of cross-validation, about the spread between folds.
Tuning also helps on the leaderboard, but less (+0.0002 public, +0.0003 private) than on
cross-validation (+0.0005), probably in part because the best of 20 settings was picked on those folds.

## Feature engineering (change in OOF ROC AUC, same folds)
| Change | Logistic regression | LightGBM |
|:--|--:|--:|
| + yes/no column for each rating level | **+0.0119** | −0.0001 |
| + rating mean, minimum, number of 5s | +0.0013 | −0.0002 |
| + key ratings × business trip / class | +0.0028 | 0.0000 |
| + all three groups | +0.0132 | −0.0001 |
| − gender | 0.0000 | −0.0001 |
| − delays | −0.0003 | −0.0002 |
| − count of "not applicable" ratings | −0.0151 | −0.0001 |

The yes/no columns lift logistic regression from 0.9368 to 0.9487. LightGBM does not gain from
any change. Details in `notebooks/04_feature_engineering.ipynb`.

## References
* Original dataset: [Airline Passenger Satisfaction (Kaggle)](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)
* No public notebooks were reused so far. Any code we base on public work will be credited here.
