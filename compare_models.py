"""Compare the models fairly, with an uncertainty range on each result.

Run from the main project folder:  python compare_models.py
"""
from honest_ml.metrics import bootstrap_ci, paired_bootstrap_diff
from sklearn.metrics import make_scorer, precision_score, recall_score
from sklearn.model_selection import (
    StratifiedKFold, cross_validate, train_test_split
)

from src.data_loader import load_heart_disease_data
from src.models import make_models


def precision(y_true, y_pred):
    return precision_score(y_true, y_pred, zero_division=0)


def cross_validation_scores(models, X, y):
    """Recall and precision of every model on the same five folds."""
    # Different folds from the ones the tuned forest uses inside its search.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scoring = {"recall": "recall", "precision": make_scorer(precision)}
    results = {}
    for name, model in models.items():
        scores = cross_validate(
            model, X, y, cv=folds, scoring=scoring, error_score="raise"
        )
        results[name] = (scores["test_recall"], scores["test_precision"])
    return results


def test_set_predictions(models, X_train, y_train, X_test):
    """Fit every model on the training set and predict the test patients."""
    return {
        name: model.fit(X_train, y_train).predict(X_test)
        for name, model in models.items()
    }


def main():
    X, y = load_heart_disease_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    y_test = y_test.to_numpy()
    models = make_models()

    print("Cross-validation on the training set (mean, std)")
    cv_results = cross_validation_scores(models, X_train, y_train)
    for name, (recall, prec) in cv_results.items():
        print(f"  {name:22} recall {recall.mean():.3f}, {recall.std():.3f}"
              f"   precision {prec.mean():.3f}, {prec.std():.3f}")

    print("\nTest set (score, 95% bootstrap interval)")
    predictions = test_set_predictions(models, X_train, y_train, X_test)
    for name, y_pred in predictions.items():
        for label, metric in [("recall", recall_score), ("precision", precision)]:
            low, high = bootstrap_ci(y_test, y_pred, metric)
            print(f"  {name:22} {label:9} {metric(y_test, y_pred):.3f}"
                  f"  [{low:.3f}, {high:.3f}]")

    print("\nTuned random forest minus the other model, same test patients")
    tuned = predictions["Tuned random forest"]
    for name in ["Logistic regression", "Random forest"]:
        for label, metric in [("recall", recall_score), ("precision", precision)]:
            low, high = paired_bootstrap_diff(
                y_test, tuned, predictions[name], metric
            )
            print(f"  vs {name:19} {label:9} [{low:.3f}, {high:.3f}]")


if __name__ == "__main__":
    main()
