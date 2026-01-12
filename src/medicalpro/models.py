import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score

def linear_regression(df: pd.DataFrame, y_col: str, X_cols: list):
    X = sm.add_constant(df[X_cols])
    y = df[y_col]
    model = sm.OLS(y, X).fit()
    return model

def logistic_regression_cv(df: pd.DataFrame, y_col: str, X_cols: list, cv: int = 5):
    X = df[X_cols]
    y = df[y_col]
    model = LogisticRegression(max_iter=2000)
    scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc')
    model.fit(X, y)
    return {"model": model, "cv_auc": float(scores.mean()), "cv_scores": scores}

def predict_auc(model, X, y):
    probs = model.predict_proba(X)[:, 1]
    return float(roc_auc_score(y, probs))
