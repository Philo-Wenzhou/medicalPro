# medicalPro — 医学统计与经典模型集成

这是一个轻量的 Python 包原型，目标是提供医学领域常用的基础统计方法和经典模型（线性回归、逻辑回归）接口，便于科研与教学演示。

快速开始：

- 安装依赖：

```bash
pip install -r requirements.txt
```

- 运行示例：

```bash
python examples/demo.py
```

结构概览：
- `src/medicalpro/`：核心库（`data`, `stats`, `models`）
- `examples/demo.py`：示例脚本
- `tests/`：简单单元测试

生成并在 README 中展示示例图表：

- 运行绘图脚本生成图像：

```bash
python examples/plot_results.py
```

- 脚本会把图像保存到 `docs/images/`，生成以下两张图：
	- `roc.png`：ROC 曲线（模型的 AUC）
	- `feature_importance.png`：逻辑回归系数条形图

下面展示了生成的示例图（在运行脚本后会显示）：

![ROC curve](docs/images/roc.png)

![Feature importance](docs/images/feature_importance.png)

