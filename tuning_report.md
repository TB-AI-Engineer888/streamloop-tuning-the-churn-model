# StreamLoop churn tuning report

The classifier is a `RandomForestClassifier` inside a scikit-learn `Pipeline`. The pipeline parses blank `TotalCharges` values, imputes missing values, scales the numeric columns, and one-hot encodes the category columns. `customerID` is not a model input. Preprocessing is fit on the training split only.

## Metric

The search scoring parameter is recall of `Churn = Yes`. StreamLoop loses far more money from a customer who churns unnoticed than from a customer who gets a retention offer they did not need. Accuracy is the scikit-learn default for a classifier and was not used. Precision and F1 are reported beside recall so the baseline and the tuned model are compared on the same three figures. The search itself optimizes recall.

## Baseline

The pipeline was trained with the default `RandomForestClassifier` hyperparameters before any search. On the held-out test set, recall is 48.1%, precision is 62.3%, and F1 is 54.3%.

## Search

`RandomizedSearchCV` ran 12 draws from the forest's supported settings, with 5-fold stratified cross-validation, `n_jobs=-1`, and `refit=True`. It was fit on the training split only. The best random-search training recall was 80.8%.

The grid was then limited to the values next to that best draw. `GridSearchCV` refined that smaller space with the same folds, the same recall score, `n_jobs=-1`, and `refit=True`. The best grid training recall was 80.9%. `best_estimator_` was not fit again by hand.

## Fold variance

Top grid candidates, from `cv_results_`:

- Rank 1: mean recall 80.9%, fold standard deviation 2.0%
- Rank 1: mean recall 80.9%, fold standard deviation 2.0%
- Rank 3: mean recall 80.8%, fold standard deviation 2.7%
- Rank 3: mean recall 80.8%, fold standard deviation 2.7%
- Rank 3: mean recall 80.8%, fold standard deviation 3.1%

The final choice is the highest mean recall, and the fold spread did not justify a lower score. Its mean validation recall is 80.9% and its fold standard deviation is 2.0%.

## Final hyperparameters

- `model__class_weight`: `balanced`
- `model__max_depth`: `4`
- `model__max_features`: `0.5`
- `model__min_samples_leaf`: `1`
- `model__min_samples_split`: `10`
- `model__n_estimators`: `100`

## Test comparison

The test set was scored once for the baseline and once for this tuned model.

| Model | Recall | Precision | F1 |
| --- | --- | --- | --- |
| Baseline | 48.1% | 62.3% | 54.3% |
| Tuned | 79.4% | 50.8% | 61.9% |

## Note for the instructor

The lesson says to share the repository link following the instructor's submission instructions. That phrase is not a link, and the lesson does not say what those instructions are. Please say what should be submitted besides this repository link.
