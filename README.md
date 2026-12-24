# Heart Disease Classifier

Predicting heart disease from 13 clinical measurements, and checking how far the scores can be trusted.

This is a learning project, not a medical tool.

## Data

The Cleveland subset of the [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease): 303 patients and 13 features. The original target runs from 0 to 4. Here, 0 means no disease and anything above 0 means disease (139 patients, 46%).

## Results

Scores on 61 held-out patients, 28 of them with disease. Ranges are 95% Wilson intervals.

| Model | Recall | Precision | Accuracy |
|---|---|---|---|
| Logistic regression | 0.929 (0.77 to 0.98) | 0.839 (0.67 to 0.93) | 0.885 (0.78 to 0.94) |
| Random forest, untuned | 0.964 (0.82 to 0.99) | 0.871 (0.71 to 0.95) | 0.918 (0.82 to 0.96) |
| Random forest, tuned (saved model) | 0.929 (0.77 to 0.98) | 0.812 (0.65 to 0.91) | 0.869 (0.76 to 0.93) |

Always predicting "no disease" would give an accuracy of 0.541 and a recall of 0.

## Conclusions

- All three models clearly beat the trivial baseline.
- The test set can't show which of the three is best. They missed 1 or 2 of the 28 patients with disease, and their ranges overlap almost completely.
- There is no evidence here that tuning helped.
- The tuned forest's test recall (0.929) is probably optimistic, because its cross-validation recall was 0.810.
- The goal was 95% accuracy. The saved model reached 86.9%, so the goal was not met.

## How it works

1. Split the patients 80/20, keeping the share of disease equal in both parts.
2. Fill missing values, scale numbers and one-hot encode categories inside a scikit-learn pipeline, so nothing is learned from the test patients.
3. Train logistic regression, a decision tree and a random forest.
4. Tune the decision tree and the random forest with 5-fold cross-validation, scored on recall because a missed patient costs more than a false alarm.
5. Save the tuned random forest and check that the reloaded model gives the same predictions.

## Run it

The library versions are pinned, and the project was tested with Python 3.11.

```bash
git clone https://github.com/yousufrashidali-dotcom/heart-disease-classifier
cd heart-disease-classifier
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m pytest             # run the tests
python compare_models.py     # compare the models, with intervals
jupyter notebook             # open the full analysis in notebooks/
```

The script and the notebook download the data, so they need an internet connection.

`compare_models.py` puts every model on the same cross-validation folds, repeats the tuning inside each fold, and measures paired differences on the same test patients. The intervals come from my own package, [honest-ml](https://github.com/yousufrashidali-dotcom/honest-ml).

## Files

```text
heart-disease-classifier/
├── compare_models.py                       fair comparison of the models
├── notebooks/heart-disease-classifier.ipynb  the full analysis
├── src/
│   ├── data_loader.py                      download the data, make the target
│   ├── evaluation.py                       calculate the metrics
│   └── models.py                           preprocessing and models
├── tests/test_models.py
├── reports/                                figures and final_metrics.json
├── models/                                 the notebook saves the model here
├── data/
└── requirements.txt
```

The saved model isn't stored on GitHub. Run the notebook to create it.
