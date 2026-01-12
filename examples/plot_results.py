"""生成并保存示例图表：ROC 曲线和特征重要性条形图。"""
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc

from medicalpro.data import load_example


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def plot_roc(y_true, y_score, out_path):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 6))
    sns.set(style='whitegrid')
    plt.plot(fpr, tpr, color='C0', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='grey', lw=1, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_feature_importance(coefs, feature_names, out_path):
    df = pd.DataFrame({'feature': feature_names, 'coef': coefs})
    df['abs'] = df['coef'].abs()
    df = df.sort_values('abs', ascending=True)
    plt.figure(figsize=(6, max(3, 0.4 * len(feature_names))))
    sns.barplot(x='coef', y='feature', data=df, palette='vlag')
    plt.title('Feature coefficients (logistic regression)')
    plt.xlabel('Coefficient')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main():
    out_dir = os.path.join(os.path.dirname(__file__), '..', 'docs', 'images')
    ensure_dir(out_dir)
    df = load_example()
    X = df[['age', 'sex', 'biomarker']]
    y = df['outcome']
    model = LogisticRegression(max_iter=2000)
    model.fit(X, y)
    probs = model.predict_proba(X)[:, 1]

    roc_path = os.path.join(out_dir, 'roc.png')
    feat_path = os.path.join(out_dir, 'feature_importance.png')
    plot_roc(y, probs, roc_path)
    plot_feature_importance(model.coef_.ravel(), X.columns.tolist(), feat_path)
    print('Saved:', roc_path)
    print('Saved:', feat_path)


if __name__ == '__main__':
    main()
