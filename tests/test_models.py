from medicalpro.data import generate_synthetic_binary_classification
from medicalpro.models import logistic_regression_cv


def test_logistic_cv():
    df = generate_synthetic_binary_classification(200, seed=1)
    res = logistic_regression_cv(df, 'outcome', ['age', 'sex', 'biomarker'], cv=3)
    assert 'cv_auc' in res
    assert res['cv_auc'] >= 0.0
