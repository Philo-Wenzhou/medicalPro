import numpy as np
import pandas as pd

def generate_synthetic_binary_classification(n=200, seed=0):
    """生成用于演示的合成二分类医学数据集。

    返回 DataFrame，包含 `age`, `sex`, `biomarker`, `outcome`。
    """
    rng = np.random.RandomState(seed)
    age = rng.normal(50, 12, n).astype(int)
    sex = rng.binomial(1, 0.5, n)
    biomarker = rng.normal(0, 1, n) + 0.02 * age - 0.5 * sex
    logits = -1 + 0.05 * age + 1.5 * biomarker - 0.8 * sex
    prob = 1.0 / (1.0 + np.exp(-logits))
    outcome = rng.binomial(1, prob)
    df = pd.DataFrame({"age": age, "sex": sex, "biomarker": biomarker, "outcome": outcome})
    return df

def load_example():
    """别名，方便导入示例数据。"""
    return generate_synthetic_binary_classification(500, seed=42)
