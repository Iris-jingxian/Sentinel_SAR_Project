[README.md](https://github.com/user-attachments/files/36742196/README.md)
# SAR 自聚焦与旁瓣抑制 — 复现说明

本目录用于**复现**自聚焦（RAFnet + 传统基线）、旁瓣抑制（MaskCNN + SVA）以及成像/解码的结果。
**不需要重新训练**：每个模块都已带训练好的权重，只需用附带的权重 + 少量测试样本推理/评估即可。

- 环境：Windows PowerShell，Python 推理使用 Anaconda（`C:\Users\Miss_\anaconda3\python.exe`）
- 依赖：`numpy`、`scipy`、`matplotlib`、`h5py`、`torch`、`torchbox`、`torchsar`
- 成像/解码的 RAW 解码需要系统 Python 3.11（`C:\Users\Miss_\AppData\Local\Programs\Python\Python311\python.exe`，已装 `sentinel1decoder==2.1.0`、`hdf5storage`）；可用环境变量 `SAR_PYTHON` 覆盖
- MATLAB 可选：运行 `AF_trad_min_entropy.m`、旁瓣 MATLAB 脚本及 `成像与解码` 下的 `.m` 时需要（R2024a 已验证）
- 所有命令请**先进入对应模块目录**再执行（脚本内部使用相对路径）

---

## 一、目录框架

```
复现/
├─ 自聚焦_RAFnet/              RAFnet 深度自聚焦（推理 + 评估，权重已带）
│   ├─ AF_rafnet.py            模型结构
│   ├─ AF_dataset.py           数据读取
│   ├─ AF_test.py              8 样本批量测试 + 对比图
│   ├─ AF_roi_defocus_test.py  3 个 ROI × 3 种散焦强度，带真值恢复率
│   ├─ AF_rafnet.yaml / AF_solver.yaml / AF_data16k.yaml
│   ├─ 权重/AF_best_valid_42.pth.tar
│   ├─ 参考结果/               历史参考指标
│   └─ 输出/                   ← 运行测试后生成的图与汇总
│
├─ 自聚焦_传统/                传统自聚焦基线（相位梯度 + 最小熵）
│   ├─ AF_trad_phase_gradient.py   相位梯度 / 谱相关（估 α₂）
│   ├─ AF_trad_min_entropy.py      最小熵（Python：粗网格 + Nelder-Mead）
│   ├─ AF_trad_min_entropy.m       最小熵（MATLAB）
│   ├─ AF_trad_plot.py             四联对比图：真值/散焦/相位梯度/最小熵
│   ├─ python/                     依赖模块（phase_error.py、datasets/sar_autofocus_dataset.py）
│   ├─ data/                       测试数据（100 个 ROI-1 样本 + manifest + matlab_input_raw.mat）
│   └─ 参考结果/
│
├─ 旁瓣_MaskCNN/               旁瓣深度学习（MaskCNN + RSVA，权重已带）
│   ├─ SL_adapter.py               MaskCNN 结构 + 推理接口
│   ├─ SL_evaluate.py              完整测试 + 出图（写到 结果/）
│   ├─ SL_verify.py                权重 / adapter / ROI / 结果一致性自检
│   ├─ SL_train.py                 训练脚本（复现训练时才需要，权重已带）
│   ├─ SL_fusion.py / SL_simulation_adapter.py / SL_rd_check.py / SL_export_mat.py / SL_summarize.py
│   ├─ SL_maskcnn_predict.m / SL_maskcnn_compare.m / SL_rd_check_matlab.m
│   ├─ 权重/  SL_maskcnn_rsva.pth、SL_maskcnn_no_rsva.pth、SL_maskcnn_stage_*.pth、SL_maskcnn_rsva.mat
│   └─ 结果/  CSV / MAT / PNG（参考结果；重跑 SL_evaluate.py 会刷新）
│
├─ 旁瓣_SVA/                   传统 SVA 旁瓣抑制
│   ├─ SL_lin_sva2d.m / SL_lin_point_metrics.m / SL_lin_demo_sva.m
│   ├─ SL_lin_run_sva.m / SL_lin_real_roi_checks.m / SL_lin_compare_mat.m
│   ├─ SL_run_sidelobe_eval.py     单点 + 72 组弱目标实验（出图到 输出/）
│   ├─ SL_cpu_sidelobe_infer.py    SVA / 网络推理接口
│   ├─ 结果/                       原交付参考结果
│   └─ 输出/                       重跑后的复现结果
│
├─ 成像与解码/                  Sentinel-1 RAW 解码 + SLC 读取 + RD 成像
│   ├─ IM_decode_s1_navigation.py   RAW 包头导航/姿态解码（Python）
│   ├─ IM_decode_s1_raw.py          RAW ECHO 解码 → MAT（Python，需系统 Python3.11）
│   ├─ IM_read_s1_raw.m             MATLAB 调用解码器并载入回波
│   ├─ IM_IQ_correction.m / IM_echo_SWST.m / IM_Shift_Delay_correction.m
│   ├─ IM_doppler_geo_parameter.m / IM_interpolate_s1_orbit.m
│   ├─ IM_Read_Data_RD.m            距离压缩+SRC+精确RCMC+方位压缩主流程
│   ├─ IM_read_slc.m                读取 SLC TIFF，交互选取 ROI 并保存参数
│   ├─ IM_batch_crop_slc.m          批量切 256×256 patch（建数据集时用）
│   ├─ IM_simulate_point.m          单点回波仿真 + RD 验证
│   ├─ IM_multi_target_simulation.m 多点目标仿真 + 剖面分析
│   ├─ 参考/                        原始参考图与系统参数说明
│   └─ 输出/                        运行成像/解码后的输出
│
└─ 数据/                       共享数据
    ├─ AF_test_sample.h5        RAFnet 测试用 8 个 patch
    ├─ AF_ca_pool.h5            RAFnet 相位系数池（ROI 测试选强度用）
    ├─ slc_params.mat           SLC 参数
    ├─ 自聚焦_ROI/              ROI_1~3_complex.mat（自聚焦 ROI 测试用）
    └─ 旁瓣_ROI/                ROI_1~3_complex.mat（旁瓣 MaskCNN/SVA 用）
```

> 注意：`自聚焦_ROI/` 与 `旁瓣_ROI/` 是**两套不同的 ROI**，分别对应自聚焦测试和旁瓣测试，不要混用。

---

## 二、一键复现命令（按顺序执行）

从 `c:\Users\Miss_\Desktop\sar_data1` 开始：

```powershell
# ================= 1. 自聚焦 RAFnet =================
cd 复现\自聚焦_RAFnet
python AF_roi_defocus_test.py          # 出 9 张 ROI 三联图 + summary_test2.txt
python AF_test.py --nsamples 8         # 出 8 张 散焦/恢复 对比图

# ================= 2. 自聚焦传统基线 =================
cd ..\自聚焦_传统
python AF_trad_phase_gradient.py       # 100 个测试样本 → CSV
python AF_trad_min_entropy.py --limit 5   # 5 个样本（全量把 5 改成 0）
matlab -batch "run('AF_trad_min_entropy.m')"
python AF_trad_plot.py                 # 出四联对比图 传统自聚焦对比.png

# ================= 3. 旁瓣 MaskCNN =================
cd ..\旁瓣_MaskCNN
python SL_verify.py                    # 完整性自检
python SL_evaluate.py                  # 完整测试 + 所有对比图 → 结果\

# ================= 4. 旁瓣传统 SVA =================
cd ..\旁瓣_SVA
python SL_run_sidelobe_eval.py         # 单点 + 弱目标实验 → 输出\simulation\

# ================= 5. 成像与解码（MATLAB） =================
cd ..\成像与解码
matlab -batch "IM_simulate_point"              # 单点仿真 + RD 验证 → 输出\sim_point_RD.jpg
matlab -batch "IM_multi_target_simulation"     # 多点仿真 + 剖面 → 输出\sim_point_multi.jpg 等
# matlab -batch "IM_read_slc"                   # SLC 读取 + 交互选 ROI（需人工点击 3 次）
# matlab -batch "IM_Read_Data_RD"               # 完整 RAW → RD 成像（较慢，需 RAW SAFE）
```

成像/解码输入说明：
- RAW SAFE 与 SLC SAFE 仍在工作区根目录（体积大，未复制进 `复现/`）；脚本默认从 `复现\成像与解码` 按 `..\..\S1A_S2_...SAFE` 查找，也可用环境变量 `SAR_RAW_SAFE` / `SAR_SLC_SAFE` 指定。
- RAW 解码用的 Python 默认是系统 Python 3.11（Anaconda 里没有 `sentinel1decoder`/`hdf5storage`），可用 `SAR_PYTHON` 覆盖。
- `IM_read_slc.m` 最后有 `ginput(3)` 交互选点；已有 ROI 可直接用 `复现\数据\` 下现成的 MAT。

如果 `python` 不是 Anaconda 的，把它替换为 `& "C:\Users\Miss_\anaconda3\python.exe"`。

---

## 三、每个模块：代码 → 输出 → 图

### 1. 自聚焦 RAFnet

| 运行脚本 | 输入 | 生成的结果 / 图 | 预期 |
|---|---|---|---|
| `AF_roi_defocus_test.py` | `数据/自聚焦_ROI/ROI_1~3_complex.mat`、`数据/AF_ca_pool.h5`、`权重/AF_best_valid_42.pth.tar` | `输出/ROI{1,2,3}_test2_{weak,mid,strong}.png`（真值 / 散焦 / 恢复三联图）、`输出/summary_test2.txt` | 9 组平均恢复率约 **77.9%** |
| `AF_test.py --nsamples 8` | `数据/AF_test_sample.h5`（8 个散焦 patch） | `输出/tests/compare_0..7.png`、`test_unfocused*.tif`、`test_focused*.tif` | 打印逐样本 ENT/CTS，平均熵约 **10.4047** |

说明：`AF_test.py` 用无参考指标（熵、对比度）；`AF_roi_defocus_test.py` 有真值 GT，可算恢复率。

### 2. 自聚焦传统基线

| 运行脚本 | 输出 | 预期 |
|---|---|---|
| `AF_trad_phase_gradient.py` | `data/classical_baseline_results.csv`（100 行） | 总体 corr ≈ **0.8569** |
| `AF_trad_min_entropy.py --limit 5` | `data/min_entropy_results.csv`、`data/matlab_autofocus_result.mat` | 5 个样本 corr ≈ 0.99；`--limit 0` 跑全量 100 个（较慢） |
| `matlab -batch "run('AF_trad_min_entropy.m')"` | `data/matlab_autofocus_result.mat`（含 `input_defocus`、`img_comp_matlab`、`alpha_opt`） | α₂ ≈ **−0.1924** |
| `AF_trad_plot.py` | **`传统自聚焦对比.png`**（真值 / 散焦 / 相位梯度 / 最小熵 四联图） | 需要上面生成的 MAT 与 CSV |

可视化说明：相位梯度与最小熵的 Python 脚本本身只输出数值，`AF_trad_plot.py` 负责把这些结果画成图。

### 3. 旁瓣 MaskCNN

| 运行脚本 | 输出 | 预期 |
|---|---|---|
| `SL_verify.py` | 仅控制台检查 | 末尾打印 `Model, RSVA, input, amplitude, axes and MAT reload checks passed.` |
| `SL_evaluate.py` | 刷新 `结果/` 下 CSV/MAT/PNG | 见下方图列表 |

`SL_evaluate.py` 会生成/刷新这些图（都在 `结果/`）：

- `point_images.png`、`point_profiles.png`：单点目标 Original / SVA / MaskCNN / Fusion
- `roi1.png`、`roi2.png`、`roi3.png`：3 个真实 ROI 四方法对比
- `roi2_detail.png`、`roi2_profiles.png`：ROI2 局部放大与剖面
- `weak.png`：弱目标典型场景剖面
- `training.png`：MaskCNN 与 No RSVA 训练/验证曲线

对应数值：独立测试集 `independent.csv`（MaskCNN MSE 0.00042160）、弱目标 `weak.csv`（72 组中 MaskCNN 幅度通过 10 组、SVA 36 组）、`roi.csv`（亮像素保留率 96.6% / 96.4% / 98.8%）。

> `结果/rd.png` 及 `rd_*.csv/mat` 是原交付参考；要生成可运行 `python SL_rd_check.py`。

### 4. 旁瓣传统 SVA

| 运行脚本 | 输出 | 预期 |
|---|---|---|
| `SL_run_sidelobe_eval.py` | `输出/simulation/`：`single_point_images.png`、`single_point_profiles.png`、`weak_target_images.png`、`weak_target_profile.png` 及对应 CSV/MAT/JSON | 单点 PSLR 约 −13.2 dB → −240 dB；72 组弱目标 SVA 幅度通过 36 组 |

说明：`旁瓣_SVA/结果/` 是原交付参考结果；重跑生成的新图写入 `旁瓣_SVA/输出/simulation/`。MATLAB 侧脚本（`SL_lin_demo_sva.m`、`SL_lin_real_roi_checks.m` 等）可选运行。

### 5. 成像与解码

| 运行脚本 | 输入 | 输出 / 图 | 说明 |
|---|---|---|---|
| `IM_simulate_point.m` | 脚本内置 SAR 参数 | `输出/sim_point_RD.jpg` | 单点回波仿真 + RD 成像验证，不依赖外部数据，可作为 RD 自检 |
| `IM_multi_target_simulation.m` | 脚本内置 5 目标参数 | `输出/sim_point_multi.jpg`、`profile_3dB.jpg`、`profile_5targets.jpg` | 多点仿真、剖面分析 |
| `IM_read_slc.m` | 工作区根目录 SLC SAFE | `输出/SLC_amplitude.jpg`、`输出/slc_params.mat`、`输出/ROI_1~3_complex.mat`/png | 交互式选取 3 个 ROI；已有 ROI 见 `复现/数据/` |
| `IM_Read_Data_RD.m` | 工作区根目录 RAW SAFE（`s1a-s2-raw-s-vh-*.dat`）+ SLC annotation XML | `输出/RD_SM.jpg`、`输出/...image_start16067_n8192_fc5405000000.mat` | 完整 RAW→回波解码→IQ/SWST/时延校正→RD 成像；耗时较长 |

调用关系：`IM_Read_Data_RD.m` → `IM_read_s1_raw` → `IM_decode_s1_raw.py`（调用 `IM_decode_s1_navigation.py`）→ `IM_IQ_correction` → `IM_echo_SWST` → `IM_Shift_Delay_correction` → `IM_doppler_geo_parameter`；`IM_read_s1_raw` 内部调用 `IM_interpolate_s1_orbit`。

---

## 四、已验证的复现指标

| 模块 | 指标 | 复现值 |
|---|---|---|
| 自聚焦 RAFnet | ROI 恢复率（9 组均值） | 77.9% |
| 自聚焦 RAFnet | 8 样本平均熵 | 10.4047 |
| 传统：相位梯度 | 100 测试样本总体 corr | 0.8569 |
| 传统：最小熵 Python (2 样本) | corr | 0.9918 |
| 传统：最小熵 MATLAB | α₂ | −0.1924 |
| 旁瓣 MaskCNN | 独立测试集 MSE | 0.00042160 |
| 旁瓣 MaskCNN | ROI 亮像素保留率 | 96.56% / 96.36% / 98.75% |
| 旁瓣 SVA | 单点 PSLR | −13.21 → −240 dB |
| 旁瓣 SVA | 72 组弱目标幅度通过 | 36 组 |
| 成像与解码 | Python 解码器导入 / MATLAB 函数解析 | 已通过（完整 RD/SLC 读取需人工运行，耗时较长） |

---

## 五、常见问题

- **需要训练集吗？** 不需要。训练好的权重已放在各模块 `权重/` 下；RAFnet 只用 8 个测试 patch + 3 个 ROI，旁瓣用 3 个 ROI + 代码生成的合成样本。
- **为什么要进子目录运行？** 脚本中的 `data/`、`../数据`、`结果/`、`输出/` 均为相对路径。
- **`输出/` 和 `结果/` 有什么区别？** `结果/` 主要是参考/固定结果目录（MaskCNN 重跑会刷新它）；`输出/` 是每次复现新生成的图与文件。
- **脚本缺失依赖？** 已删除两个依赖不全的可选脚本（原锐度搜索 H5 基线、RAFnet 对比流水线），当前目录下所有脚本均可直接运行。
