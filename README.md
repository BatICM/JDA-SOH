[README.md](https://github.com/user-attachments/files/37037340/README.md)
# 基于 JDA 与 GCN-LSTM 的锂离子电池 SOH 估计

从局部充电曲线提取特征，用联合分布适配（JDA）对齐源域与目标域，再用 GCN-LSTM 预测连续循环窗口末端的电池健康状态（SOH）。

## 快速开始

在本目录下使用 Python 3.9 环境。开发环境为 Windows、Python 3.9.25、PyTorch 2.2.1 和 CUDA 12.1。训练脚本优先使用可用的 CUDA 设备，也支持 CPU。MIT 数据约 7.2 GB，加载时需预留足够内存。

```bash
python -m pip install -r requirements.txt
python MIT_main.py
python plot_results.py MIT_main
```

以上命令安装依赖、运行 MIT 四组实验并生成 `figures/MIT_main.png`。训练和绘图可分别执行。已有预测结果时，只需执行对应的绘图命令。

## 实验入口

| 实验 | 训练 | 绘图 | 参数文件 |
|---|---|---|---|
| MIT 四组主实验 | `python MIT_main.py` | `python plot_results.py MIT_main` | `configs/mit_main.py` |
| MIT 三批次留一工况验证 | `python MIT_CV.py` | `python plot_results.py MIT_CV` | `configs/mit_cv.py` |
| 自采数据组内留一验证 | `python Selfdata_CV.py` | `python plot_results.py Selfdata_CV` | `configs/selfdata.py` |

默认随机种子为 42，每折独立训练 100 轮。模型、预测和指标写入 `results/` 下的同名实验目录，图片写入 `figures/`。使用相同设置重新运行会覆盖同名文件。

- **MIT 主实验**按 A～D 四组分别训练。四联图中深色实线为真实 SOH，蓝色带点曲线为预测值，内嵌直方图显示预测值减真实值的分布。
- **MIT 交叉验证**在每个批次内依次留出一种充电工况，其余工况作为源域。三个批次分别为 22、41、8 折，共 71 折、124 块电池。沿用 Hampel 滤波处理训练及评价标签。预测表同时保留原始标签和滤波状态。汇总图分别按工况和电池等权平均。
- **自采交叉验证**按 (0, 2, 6)、(1, 4, 8)、(3, 5, 7) 分组。每组轮流留出一块目标电池，其余两块用于训练，共九折。按各电池实测容量峰值裁剪循环并确定参考容量，仅平滑源域训练标签，评价使用未平滑的 SOH。图中展示每折的 MAE、RMSE 和有符号误差分布。

误差指标的单位为 SOH 百分点。目标域无标签特征参与离线适配。若 JDA 达到迭代上限仍未收敛，程序会提示并使用最后一次投影。

## 数据

- 已包含预处理后的 MIT 数据 `data/batch123_merged.pkl`，可直接运行两项 MIT 实验。
- 已包含自采数据 `data/self_data_merged.pkl`（约 863 MB），涵盖 `self_c0` 至 `self_c8` 共 9 块电池，可直接运行自采数据三组九折交叉验证。

两个 PKL 均按电池编号索引。每块电池的 `cycles` 按原始循环编号索引，每个循环含等长的 `V`（伏）、`I`（安）和 `t`（分钟）数组。`summary` 中的 `QC` 为充电容量（安时），与按编号升序排列的循环一一对应。只加载来源可信的 PKL 文件。
