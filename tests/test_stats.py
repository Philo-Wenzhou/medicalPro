from medicalpro.data import generate_synthetic_binary_classification
from medicalpro.stats import t_test, chi2_test, pearson_corr


def test_stats_outputs():
    df = generate_synthetic_binary_classification(100, seed=0)
    t = t_test(df, 'outcome', 'age', 0, 1)
    assert 'p' in t
    c = chi2_test(df, 'sex', 'outcome')
    assert 'chi2' in c
    p = pearson_corr(df, 'biomarker', 'age')
    assert 'r' in p
