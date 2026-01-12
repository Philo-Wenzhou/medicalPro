import pandas as pd
import numpy as np
from scipy import stats

def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """返回描述性统计（DataFrame.describe() 的结果）。"""
    return df.describe()

def t_test(df: pd.DataFrame, group_col: str, value_col: str, group1, group2) -> dict:
    a = df[df[group_col] == group1][value_col].dropna()
    b = df[df[group_col] == group2][value_col].dropna()
    res = stats.ttest_ind(a, b, nan_policy='omit')
    return {"t": float(res.statistic), "p": float(res.pvalue)}

def chi2_test(df: pd.DataFrame, col1: str, col2: str) -> dict:
    cont = pd.crosstab(df[col1], df[col2])
    chi2, p, dof, expected = stats.chi2_contingency(cont)
    return {"chi2": float(chi2), "p": float(p), "dof": int(dof), "expected": expected}

def pearson_corr(df: pd.DataFrame, col1: str, col2: str) -> dict:
    clean = df[[col1, col2]].dropna()
    r, p = stats.pearsonr(clean[col1], clean[col2])
    return {"r": float(r), "p": float(p)}
