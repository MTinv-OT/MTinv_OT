# MTinv_OT 中文快速入门

[项目首页](../README.md) · [实验与参数说明](experiments.md) · [示例代码](../examples/)

这个工具箱用 PyTorch 做一维和二维大地电磁正反演。第一次使用时，可以在 CPU 上用同一份合成观测对比最优传输（OT）和均方误差（MSE），再按研究问题选择完整的实验笔记本。

## 安装和运行

在 Python 3.10 或更新版本的独立环境中执行以下命令。需要特定 CPU 或 CUDA 版本时，先安装对应的 [PyTorch](https://pytorch.org/get-started/locally/)。已有本地仓库时，从仓库根目录执行最后两行即可。

```bash
git clone https://github.com/MTinv-OT/MTinv_OT.git
cd MTinv_OT
python -m pip install -e .
python examples/compare_2d.py
```

[二维示例](../examples/compare_2d.py)使用 7 个测站、6 个频率和 1% 的高斯阻抗噪声。两个方法各更新一次，用于检查环境。要增加迭代次数并保存输入模型与响应曲线，可运行

```bash
python examples/compare_2d.py --epochs 20 --figure test_results/survey.png
```

![左侧为低阻体及七个测站，右侧为中心测站静位移前后的 TE 视电阻率和加噪观测。](survey.png)

橙色三角标记中心测站。参数 `static_shift_log` 指定阻抗幅值的常用对数偏移量。这里两个极化方向都取 0.15，阻抗幅值乘以约 1.41，视电阻率乘以约 2。无噪声时相位保持不变。具体设置见[静位移说明](experiments.md#static-shift)。

## 读懂末尾的结果表

- `6dot` 将频率、测站位置和 TE、TM 两组视电阻率与相位组合为六维点。示例用 `reach=0.05` 做非平衡匹配。`mse` 在原测站和频率位置计算加权残差。
- `Data RMS` 衡量标准化数据残差，受观测误差和误差下限影响。静位移存在时，拟合受干扰的观测也可能产生虚假结构。
- `log10(rho) RMSE` 衡量地下模型对数电阻率的误差，越小越好。`SSIM` 衡量结构相似性，越高越好。两者均排除空气层，需要已知真模型。

脚本在最后一次更新后重新正演并计算三项指标。比较方法时还应核对随机种子、实际迭代数、停止条件和耗时。一次短跑的分数不足以判断哪种方法更稳健。

## 继续实验

| 目标 | 入口 |
| --- | --- |
| 一维层状模型 | 单独运行 `python examples/invert_1d.py --epochs 800 --plot` |
| 对比收敛曲线 | [COMMEMI 2D-1 和 2D-4](../tests/synthetic/convergence/) |
| 测试不同噪声 | [1%、2%、4% 高斯噪声](../tests/synthetic/noise_compare/) |
| 测试部分测站的静位移 | [随机静位移实验](../tests/synthetic/random_static/) |
| 处理实测数据 | [AKBST](../tests/AKBST-AMT-L08/) 与 [Cascadia](../tests/Cascadia/) 需另行取得 EDI 文件，并修改 `EDI_DIR` |

运行笔记本或回归测试时，在仓库根目录执行

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m jupyter lab
```

Jupyter 内核应与安装环境一致。二维模块会修改 PyTorch 的默认浮点类型，请将一维和二维示例放在不同的 Python 进程或内核里运行。发表结果时请引用 [Zenodo 记录](https://doi.org/10.5281/zenodo.22636468)，并注明实际使用的版本或 Git 提交号。
