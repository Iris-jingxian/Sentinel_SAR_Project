# 林嘉欣｜传统 SVA 与旁瓣抑制评估

## 1. 交付状态（请据实填写周报）

本增量包根据项目 `docs/01_team/Resource_Allocation.md` 中林嘉欣的三项任务，以及
`docs/02_requirements/requirements.md` 的旁瓣、主瓣、相位、弱目标与虚假峰检查要求编制。
只增加独立子目录，不改动成像、自聚焦或郭涵卓的训练代码。

| 任务 | 状态 |
|---|---|
| MATLAB 二维 SVA | 已提供代码；当前环境无 MATLAB/Octave，需在本机运行 |
| MATLAB 距离/方位 PSLR、ISLR、−3 dB 宽度、峰值与相位 | 已提供函数和示例；本机 MATLAB 待运行 |
| Python 同公式数值参考、单点保真 | 已实际运行，6 项数值单元检查通过 |
| 强弱相邻目标与虚假峰检查 | 已运行 72 个理想仿真场景；有失败案例 |
| 512×512 CPU 推理接口 | 已用临时恒等模型验证接口；不是实际网络结果 |
| 真实 Sentinel-1 ROI SVA / 三组对照 | 脚本已提供；缺少本环境可读取的真实 MAT 数据，未运行 |
| 郭涵卓训练模型推理与三组实测对照 | 缺少实际权重和网络接口，未运行 |
| 论文或参考图片的真实结果复现 | 未证明；不能用本仿真替代 |

`results/lin_sidelobe/simulation/` 中为实际执行 Python 代码生成的结果，非 MATLAB 运行记录。
`traditional_network_comparison.csv` 是当前阶段表，Network 列明确标为 NA。
本项目真实数据仍使用仓库原有的 `data/ROIs/`，不重复上传数据集。

## 2. 算法与指标

对复数输入 z 和沿当前维度间隔 k 的两个邻居之和 s，采用共同实权重
`w = clip(-Re(conj(s)*z)/|s|^2, 0, 0.5)`，输出 `z+w*s`；当 `s=0` 时 w=0。
该权重最小化局部输出模方；二维实现先列向滤波，再行向滤波；不循环边界。
它是经典三点 SVA 的复数联合权重、可分离整数间隔实现，而非完整的非整数采样广义 SVA。
本实验使用四倍采样的理想矩形频谱 sinc 点响应（相当于一倍分辨单元为 4 像素），故 k=4。
真实 SLC 可能已加窗、频谱非理想，k 必须结合有效带宽、采样率与孤立点 PSF 确认；
用 k=1 只能称为试运行，不能声称已确定适用参数。

- PSLR = 20 log10(最大旁瓣幅度 / 主瓣峰值幅度)，ISLR = 10 log10(旁瓣能量 / 主瓣能量)，值越负通常旁瓣越低。
- 两个方向分别沿原始峰值所在行/列取剖面；对所有方法使用同一原始第一零点主瓣门、同一有限剖面范围。
- −3 dB 宽度取相对方法自身主瓣峰值的 1/sqrt(2) 幅度交点，用线性插值测量；无有效交点记 NA。
- 峰值幅度变化和相位误差固定在原始峰值像素，不允许逐图归一化掩盖损失；同时报告剖面峰值偏移。
- 仿真无已知米制间距，故 width_3db_m 为 NA；不把像素宽度当作米。
- 数值下限 -240 dB 是防止 log(0) 的报告阈值，不是测得的物理动态范围。
- 强弱目标测试：0 dB 强目标、-15/-20/-25/-30 dB 弱目标，间隔 6/10/14 px，弱目标相位 0/90/180°，行列各一组，合计 72 例。无噪声相干叠加。
- 弱目标检出判据：真值中心 ±1 px 内存在 3×3 局部最大，幅度不小于 max(强目标真值 -35 dB，弱目标真值的一半)；此判据仍可能将强目标旁瓣误认作弱目标。
- 幅度误差按弱目标真值中心像素与孤立弱目标真值比较，容差 ±3 dB；误差包括强目标相干串扰。
- 新增峰定义：在两目标第一零点矩形门外、避开边缘 8 px，超过强目标真值 -35 dB 的新局部最大，与原图峰在 Chebyshev 距离 1 px 内不重复计数。阈值依赖、不是实际场景的虚假目标真值。
- 真实扩展目标/线状目标不能直接当作点目标算 PSLR/ISLR。无已验证孤立点和门限时，仅输出全景诊断及同尺度图。

参考：Stankwitz, Dallaire, Fienup, “Nonlinear apodization for sidelobe control in SAR imagery,” IEEE Transactions on Aerospace and Electronic Systems, 1995；
以及 [SVA 方法综述/复数实现讨论](https://pmc.ncbi.nlm.nih.gov/articles/PMC12788047/)。
项目来源：[正式算力分工](https://github.com/Iris-jingxian/Sentinel_SAR_Project/blob/main/docs/01_team/Resource_Allocation.md)、
[需求](https://github.com/Iris-jingxian/Sentinel_SAR_Project/blob/main/docs/02_requirements/requirements.md)、
[真实 SLC 读取](https://github.com/Iris-jingxian/Sentinel_SAR_Project/blob/main/matlab/read_slc.m)。

## 3. 目录和环境

- `matlab/lin_sidelobe/lin_sva2d.m`：独立复数 SVA 接口。
- `lin_point_metrics.m`：MATLAB 点目标指标函数。
- `lin_demo_sva.m`：独立 512×512 仿真、CSV、MAT、图；若现有 Python fixture 在，核对 MATLAB 和 Python 结果最大差异。
- `lin_run_sva.m`：读取真实 ROI 并输出 SVA 复数 MAT 和图。
- `lin_compare_mat.m`：MATLAB 对同一输入的 Original/SVA/Network 进行评价。
- `python/lin_sidelobe/run_sidelobe_eval.py`：参考实现、实验、弱目标和真实 ROI/网络联合评价。
- `python/lin_sidelobe/cpu_sidelobe_infer.py`：独立 CPU 网络推理（TorchScript 或组员适配器）。
- `results/lin_sidelobe/simulation/`：实际数值结果、图、JSON 运行记录和小型仿真 MAT。

建议 Python 3.10+、NumPy、SciPy、Matplotlib、PyTorch CPU（项目现有 requirements 已列出依赖）。
普通 MAT v5/v7 使用 SciPy；若为 v7.3，再装 `hdf5storage`。
当前环境运行版本与单元测试见 `run_metadata.json` 和 `test_log.json`。
MATLAB 代码使用基本矩阵运算、table/writetable 和绘图函数，建议 R2020b 或更新版本；
没有 GPU 依赖，也无需额外 Signal Processing Toolbox 才能运行本模块。

## 4. 复现顺序（从仓库根目录执行）

### A. MATLAB 本机单点仿真（提交前必须实际跑）

在 MATLAB Command Window 中：

```matlab
addpath(fullfile(pwd,'matlab','lin_sidelobe'));
lin_demo_sva
```

输出到 `results/lin_sidelobe/matlab_sim/`。若 Python 仿真 MAT 已在仓库中，
该示例会验证 MATLAB/Python 输入输出最大绝对误差 < 1e-10；
如果失败，保留错误记录并排查，不宣称已通过 MATLAB。

### B. Python 仿真复现（不需要 GPU 或训练权重）

```bash
python python/lin_sidelobe/run_sidelobe_eval.py --out results/lin_sidelobe/simulation_rerun
```

输出目录必须为空或尚不存在，避免旧文件混进新结果。运行时间取决于本机。
比较 `single_point_metrics.csv`、`weak_target_summary.csv` 与随包结果；
计时字段不要求完全相同。图像全部采用原始输入共同的幅度参考。

### C. 真实 ROI 测试

实际 `read_slc.m` 保存变量 `roi_complex`，真实 SLC 的行是方位向，列是距离向。
旧 RD 脚本中的数组行是距离向、列是方位向，不能混用。
项目首页称 ROI 2 是强目标区，正式算力分配称 ROI 1 是强目标区，建议核对两者图像，
至少测试 ROI 1 与 ROI 2，另外用 ROI 3 观察边缘和复杂场景。

在 MATLAB 中先试运行（以下 [1 1] 仅为探索用参数，不是已核实 SLC 最优间隔）：

```matlab
addpath(fullfile(pwd,'matlab','lin_sidelobe'));
lin_run_sva('data/ROIs/ROI_2_complex.mat', ...
  'results/lin_sidelobe/roi2_local/sva.mat',[1 1],'azimuth','roi_complex');
```

也可以调用 Python 参考算法：
```bash
python python/lin_sidelobe/run_sidelobe_eval.py --roi data/ROIs/ROI_2_complex.mat --step 1 1 --out results/lin_sidelobe/roi2_python
```

或者将 MATLAB 结果作为真正的 SVA 基线，避免另算：

```bash
python python/lin_sidelobe/run_sidelobe_eval.py --roi data/ROIs/ROI_2_complex.mat --step 1 1 --sva-mat results/lin_sidelobe/roi2_local/sva.mat --out results/lin_sidelobe/roi2_matlab_eval
```

以上 `--step` 必须与实际 MATLAB 参数一致；本机完成后在 JSON 中备注参数依据。
如需定量评估，先从原始图挑选独立点目标，检查两方向第一零点和剖面边界，
再追加 `--point ROW COL --gate RLO RHI CLO CHI --span 48`（全部为 Python 0-based、包含两端）。
不要直接照搬示例坐标。若提供真实像素间距，可追加 `--spacing ROW_METERS COL_METERS`。
MATLAB 函数相应使用 1-based 坐标。

### D. 接收郭涵卓的实际网络（CPU，不重新训练）

向郭涵卓索要：训练权重、网络类/结构、归一化方式、I/Q 通道顺序、
模型输出含义、复数恢复方式、训练日志及测试集划分。

首选让他导出适合 CPU 的 TorchScript，**只有**满足以下契约才可直接使用：
- 输入 float32 `[1,2,512,512]`，通道顺序 real/imag，除以原图最大幅度。
- 输出同形状 float32 real/imag、同归一化标度。推理端乘回原始幅度。
- 如果真实 SVNN/CNN+RSVA 需要不同格式、频域数据、输出权重图等，不能强行调用默认接口；
  请郭提供适配文件，见 `team_adapter_template.py`。

将实际模型保存至 `weights/`（下面的路径是约定示例，不是已存在的权重）。
在仓库根目录运行：

```bash
python python/lin_sidelobe/cpu_sidelobe_infer.py --input data/ROIs/ROI_2_complex.mat --weights weights/sidelobe_cpu.pt --output results/lin_sidelobe/roi2_network/network.mat
```

如果使用 state_dict，且适配器已由组员按训练契约实现：

```bash
python python/lin_sidelobe/cpu_sidelobe_infer.py --input data/ROIs/ROI_2_complex.mat --weights weights/svnn_best.pth --adapter python/team_sidelobe_adapter.py --output results/lin_sidelobe/roi2_network/network.mat
```

真实三组同尺度对照（MATLAB SVA + 网络 CPU 推理 + Python 评价）：

```bash
python python/lin_sidelobe/run_sidelobe_eval.py --roi data/ROIs/ROI_2_complex.mat --step 1 1 --sva-mat results/lin_sidelobe/roi2_local/sva.mat --weights weights/sidelobe_cpu.pt --out results/lin_sidelobe/roi2_three_methods
```

若采用 `.pth`，同时提供相应 `--adapter`。对真正独立的点目标追加上述 `--point` 和 `--gate`。
要验证网络主瓣与弱目标，可运行固定合成场景（网络如果只支持真实分布，仍需报告分布差异）：

```bash
python python/lin_sidelobe/run_sidelobe_eval.py --weights weights/sidelobe_cpu.pt --out results/lin_sidelobe/simulation_three_methods
```

以上脚本会实际调用网络并输出 Network 行。如果权重缺失或输入输出不兼容，立即报错，
不会退回 SVA 或恒等映射假装网络推理成功。JSON 保存权重 SHA256 及 CPU 计时。
不要把本包测试用的临时恒等模型当成郭的模型；它没有随包交付。

## 5. 已运行数值实验结论

原图 PSLR（距离/方位）为 -13.165/-13.208 dB，ISLR 为 -10.070/-10.074 dB；
SVA 达到 -240 dB 报告下限（理想无噪声矩形频谱仿真），主瓣宽度分别保持
3.551 / 3.528 px，参考峰值幅度变化 0 dB、相位误差 0°。
不可据此声称实际 SAR 旁瓣可降低至 -240 dB。

72 个强弱目标组合中：
原图/ SVA 局部峰检出 62/38；同时检出且幅度误差 ≤ 3 dB 为 10/36；
弱目标中心幅度绝对误差中位数 8.11/3.73 dB。
SVA 改善幅度误差，但并未完全保留弱目标；局部峰检出可能下降。
在指定 -35 dB 阈值、空间匹配规则下未出现新增门外峰；不代表其他阈值也没有假峰。
完整的逐例记录见 `weak_target_cases.csv`。

## 6. GitHub 提交建议

先更新本地仓库，并创建分支 `lin/sva-evaluation`；将 ZIP 内的四个目录合并到仓库根目录，
只增加其中的 `lin_sidelobe` 子目录。不要替换仓库整个 matlab/python/docs/results 目录。
如同名文件已存在，先 diff 再决定如何合并。

```bash
git status
git switch main
git pull --ff-only origin main
git switch -c lin/sva-evaluation
# 此时解压并合并新增文件
git add matlab/lin_sidelobe python/lin_sidelobe docs/lin_sidelobe results/lin_sidelobe/simulation
git diff --cached --stat
git commit -m "Add complex SVA baseline and reproducible sidelobe evaluation"
git push -u origin lin/sva-evaluation
```

GitHub 页面创建 Pull Request：base=main, compare=lin/sva-evaluation。
只提交自己负责模块；本包不含真实 ROI 大数据或模型权重。
在 PR 中明确：Python 仿真已运行，MATLAB 本机/真实 ROI/实际网络对照需按实际结果补充。
本包为辅助生成代码，提交者应自行阅读、验证并遵守课程 AI 使用及署名规范。
