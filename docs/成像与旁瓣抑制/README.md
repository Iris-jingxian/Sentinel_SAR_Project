# Sentinel-1A 条带成像与旁瓣抑制

[结题报告](结题报告.pdf) 汇总了成像、仿真和实测结果。下载仓库后，在根目录打开 [影像对读.html](../../影像对读.html) 可离线查看配准结果、三块真实 ROI 与点目标剖面。

## 实验结果

| 实验 | 观测结果 | 记录 |
| --- | --- | --- |
| VH 原始回波成像 | 起始脉冲 19139、10000、28000 的留出行幅度相关系数分别为 0.930、0.954、0.890 | [配准结果](../../results/final/registration.csv) · [两种实现的差异](../../results/final/cross_vh.csv) |
| 单点与五点成像 | MATLAB 与 Python 的峰值坐标一致，五点最大定位误差 0.531 像素 | [定位表](../../results/guo_sar/rd_points.csv) · [双向剖面](../../results/guo_sar/rd.png) |
| 旁瓣抑制 | MaskCNN 的单点峰值旁瓣比降低约 22 dB，主瓣宽度变化小于 0.033% | [单点指标](../../results/final/single.csv) · [训练曲线](../../results/guo_sar/training.png) · [消融](../../results/guo_sar/independent.csv) |
| 相邻强弱点 | 固定 72 组中 SVA 通过 36 组，MaskCNN 通过 10 组。另取 96 组加噪仿真，双点拟合加残差保护后通过 93 组，新增峰 15 个 | [固定 72 组](../../results/guo_sar/weak.csv) · [216 组汇总](../../results/final/summary.csv) · [独立 96 组](../../results/final/noise_summary.csv) |
| 真实影像 | 三块 ROI 的 SVA 亮像素保留率为 90.979%～98.125%，MaskCNN 为 96.360%～98.750% | [原图位置](../../results/final/origins.csv) · [实测结果](../../results/guo_sar/roi.csv) · [ROI 2 局部剖面](../../results/guo_sar/roi2_profiles.png) |

亮像素门限取各输入图峰值的 10%。双点拟合和残差保护只在模拟点目标上评估。实测数据均来自同一轨次。

## 在仓库根目录运行

在独立的 Python 环境中执行以下命令。测试使用 Python 3.13、PyTorch 2.8 CPU 和 MATLAB R2025a。

    python -m pip install -r gui/requirements.txt
    python reproduce.py --quick
    python python/guo_sar/verify.py
    python gui/launch.py

Windows 激活该环境后也可双击 Start_SAR.cmd。应用默认地址为 http://127.0.0.1:18653/ 。MATLAB 实时调用需要与版本匹配的 MATLAB Engine，可用 SAR_ENGINE_PYTHON 指定单独的解释器。

快速复核使用仓库内的 MAT 和 CSV。命令 python gui/test_group.py 会生成自聚焦诊断样本，并验证处理和导出流程。命令 python reproduce.py --side 使用现有权重重新计算旁瓣结果。改用 --train 会重新训练并覆盖权重，建议在工作副本中操作。

## 原始数据

数据由 NASA ASF DAAC 分发。Contains modified Copernicus Sentinel data 2025.

- S1A_S2_RAW__0SDV_20250303T140022_20250303T140047_058141_072E7E_7DD0
- S1A_S2_SLC__1SDV_20250303T140022_20250303T140047_058141_072E7E_5C22

完整结题包中的 SAR/data/VH 目录包含 VH 测量、标注和校验记录。将该目录放到仓库的 data/VH 后，执行 python reproduce.py 可校验原始文件并复核 ROI 位置。执行 python reproduce.py --imaging 可用 MATLAB 重新聚焦。执行 --all 还会训练模型、重算旁瓣并核对 MATLAB 输出。MATLAB 需在 PATH 中，或设置 SAR_MATLAB 指向 matlab.exe。
