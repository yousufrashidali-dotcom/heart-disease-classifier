from scipy.stats import randint
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERICAL_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = [
    "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"
]


def make_preprocessor():
    """Fill missing values, scale numbers and one-hot encode categories."""
    numerical = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numerical, NUMERICAL_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


def make_pipeline_for(classifier):
    """Join preprocessing and a classifier, so both are fitted together."""
    return Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", classifier),
    ])


def make_tuned_forest(n_iter=20):
    """Random forest that searches for its own settings whenever it is fitted."""
    settings = {
        "classifier__n_estimators": randint(100, 501),
        "classifier__max_depth": [None, 5, 8, 10, 15, 20],
        "classifier__min_samples_split": randint(2, 20),
        "classifier__min_samples_leaf": randint(1, 10),
        "classifier__max_features": ["sqrt", "log2"],
        "classifier__class_weight": [None, "balanced"],
    }
    return RandomizedSearchCV(
        make_pipeline_for(RandomForestClassifier(random_state=42)),
        param_distributions=settings,
        n_iter=n_iter,
        scoring="recall",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        random_state=42,
        n_jobs=-1,
    )


def make_models(n_iter=20):
    """All models to compare, from a trivial baseline to a tuned forest."""
    return {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": make_pipeline_for(
            LogisticRegression(max_iter=1000)
        ),
        "Random forest": make_pipeline_for(
            RandomForestClassifier(random_state=42, class_weight="balanced")
        ),
        "Tuned random forest": make_tuned_forest(n_iter),
    }
