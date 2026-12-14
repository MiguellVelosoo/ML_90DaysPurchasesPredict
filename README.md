# 90-Day Repeat Purchase Prediction

Project of the Machine Learning course, NOVA IMS, 2026/2027.

*Everything & Then Some* is a wholesale company. For each purchase, the model predicts whether the same customer buys again within the following 90 days (binary classification, target `repeat_purchase_90d`).

## Files

| File | What it is |
|---|---|
| `ProjectML_2627_executed.ipynb` | The project notebook, with all the outputs |
| `requirements.txt` | The package versions used (Python 3.12) |

## What the notebook does

1. **Business needs**: the question and how a prediction would be used.
2. **Data exploration and preprocessing**: cleaning, missing and implausible values, and features that describe how often and how regularly each customer buys, built only with information from the past.
3. **Classification and optimisation**: nine algorithms and a baseline, feature selection (filters, LASSO and RFE), grid search and ensembles, all assessed with a chronological validation (5 expanding folds with a 90-day gap) and a final out-of-time holdout.
4. **Open-ended section**: comparison of feature sets, error analysis and choice of the decision threshold.
5. **Deployment**: the final model is trained on all the training data and writes the Kaggle submission file.

## Results

| | |
|---|---|
| Final model | Soft voting of the tuned Random Forest, Gradient Boosting, SVM, Logistic Regression and MLP |
| Chronological validation | ROC-AUC 0.798, accuracy 0.724 |
| Out-of-time holdout | ROC-AUC 0.809 |
| Kaggle (public leaderboard) | F1 0.798, with the maximum-F1 threshold (0.436) |

The signal is in how often and how regularly the customer buys. The model is weak on first purchases (AUC close to 0.6), and performance levels off near an AUC of 0.80 with the available data.

## How to run

The data files are not in this repository, because they belong to the course competition.

1. Put `train.csv`, `test.csv`, `clientes.csv` and `sample_submission.csv` in a `data/` folder next to the notebook.
2. Install the packages with `pip install -r requirements.txt` (Python 3.12).
3. Open the notebook and run all the cells. A full run takes about 40 to 60 minutes.

Keep scikit-learn at version 1.9.x: version 1.10 removed the `penalty` argument of `LogisticRegression`, which the notebook uses.
