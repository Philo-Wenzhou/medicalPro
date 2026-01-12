"""示例：演示如何使用 `medicalpro` 包进行基础统计与模型训练评估。"""
from medicalpro.data import load_example
from medicalpro.stats import descriptive_stats, t_test, chi2_test, pearson_corr
from medicalpro.models import linear_regression, logistic_regression_cv, predict_auc


def main():
    df = load_example()
    print("Descriptive stats:\n", descriptive_stats(df))
    print("T-test (age by outcome):", t_test(df, 'outcome', 'age', 0, 1))
    print("Chi2 (sex vs outcome):", chi2_test(df, 'sex', 'outcome'))
    print("Pearson (biomarker vs age):", pearson_corr(df, 'biomarker', 'age'))

    lm = linear_regression(df, 'biomarker', ['age', 'sex'])
    print(lm.summary())

    logres = logistic_regression_cv(df, 'outcome', ['age', 'sex', 'biomarker'])
    print('Logistic CV AUC mean:', logres['cv_auc'])
    auc = predict_auc(logres['model'], df[['age', 'sex', 'biomarker']], df['outcome'])
    print('Train AUC:', auc)


if __name__ == '__main__':
    main()
