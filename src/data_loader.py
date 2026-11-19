
import pandas as pd
from ucimlrepo import fetch_ucirepo


def load_heart_disease_data():
    """
    Load the UCI Heart Disease dataset.

    Returns
    -------
    X : pandas.DataFrame
        Input features.

    y : pandas.Series
        Binary target:
        0 = No heart disease
        1 = Heart disease
    """

    heart_disease = fetch_ucirepo(id=45)

    x = heart_disease.data.features.copy()

    original_target = heart_disease.data.targets["num"].copy()

    original_target = pd.to_numeric(
        original_target,
        errors="coerce"
    )

    y = (original_target > 0).astype(int)

    return x, y
