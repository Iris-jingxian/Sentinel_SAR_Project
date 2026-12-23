#!/usr/bin/env python3
"""AF_trad_min_entropy.py — 最小熵自聚焦基线（批量版，复刻修复后的 matlab_min_entropy_autofocus.m）。

对 test 集每个样本：
  1. 网格粗扫 α₂ ∈ [-2.5, 2.5]（对称覆盖正负；原 MATLAB 只扫正半轴是 bug）
  2. Nelder-Mead 精修 [α₂, α₃]（scipy 等价 fminsearch）
  3. 只用二次项补偿（n_orders=1，与经典相位梯度法 / RAFnet 同口径）→ 与干净图相关

产出：
  data/min_entropy_results.csv（逐样本，字段对齐 classical_baseline_results.csv）
  控制台：按强度 + 总体 corr 汇总
  并重写首样本 data/matlab_autofocus_result.mat（供 compare_baselines.py 单样本可视化）

与 matlab_min_entropy_autofocus.m 的对应关系：
  - 目标函数 entropy_per_bin  <->  per-range-bin 能量加权熵
  - a2_grid = linspace(-2.5,2.5,101)  <->  同
  - fminsearch(obj,[a2_init,0])  <->  scipy.optimize.minimize(method='Nelder-Mead')
  - 相位约定：phase_vector 用 fftfreq（DC 在前），与 phase_error.py 一致
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent / "python"))
from datasets.sar_autofocus_dataset import SARAutofocusDataset  # noqa: E402
from phase_error import phase_vector, apply_phase_compensation  # noqa: E402


def entropy_per_bin(img_comp: np.ndarray) -> float:
    """复刻 matlab_min_entropy_autofocus.m 的 per-range-bin 能量加权熵。"""
    amp = np.abs(img_comp)
    bin_energy = amp.sum(axis=1)
    total = bin_energy.sum() + 1e-12
    p = amp / (bin_energy[:, None] + 1e-12)
    H = -(p * np.log2(p + 1e-12)).sum(axis=1)
    return float(((bin_energy / total) * H).sum())


def load_clean(r: dict) -> np.ndarray:
    cm = loadmat(r["clean_path"])
    return cm["roi_complex"] if "roi_complex" in cm else next(
        v for k, v in cm.items() if not k.startswith("__") and isinstance(v, np.ndarray) and np.iscomplexobj(v))


def corr_with_clean(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(np.abs(a).ravel(), np.abs(b).ravel())[0, 1])


def estimate_alpha(raw: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    """网格粗扫 + Nelder-Mead 精修，返回 (α₂, α₃, a2_grid, E_grid)。

    目标函数内部预计算 FFT（只 IFFT 每次），并把 [α₂, α₃] 之外的高阶系数置 0。
    """
    n_az = raw.shape[1]
    X = np.fft.fft(raw, axis=1)  # 预计算 FFT，obj 每次只做 IFFT

    def obj(alpha: np.ndarray) -> float:
        a = np.zeros(6)
        a[0], a[1] = float(alpha[0]), float(alpha[1])
        phi = phase_vector(n_az, a)
        comp = np.fft.ifft(X * np.exp(-1j * phi[None, :]), axis=1)
        return entropy_per_bin(comp)

    # 1. 网格粗扫：正负对称，覆盖 weak(|Q|≈1.5)~strong(|Q|≈22) 的 Q
    a2_grid = np.linspace(-2.5, 2.5, 101)
    E_grid = np.array([obj(np.array([a, 0.0])) for a in a2_grid])
    a2_init = float(a2_grid[int(np.argmin(E_grid))])

    # 2. Nelder-Mead 精修 [α₂, α₃]（等价 fminsearch）
    res = minimize(obj, x0=np.array([a2_init, 0.0]), method="Nelder-Mead",
                   options={"maxiter": 300, "xatol": 1e-6, "fatol": 1e-8})
    a2, a3 = float(res.x[0]), float(res.x[1])
    return a2, a3, a2_grid, E_grid


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("data/sim/defocus/unified/manifest.csv"))
    p.add_argument("--split", type=str, default="test", help="用哪个 split（走 manifest 的 split 列）")
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 个样本（0=全部），便于验证")
    p.add_argument("--out", type=Path, default=Path("data/min_entropy_results.csv"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ds = SARAutofocusDataset(args.manifest, split=args.split, normalize=False)
    rows = ds.rows if args.limit <= 0 else ds.rows[: args.limit]
    print(f"最小熵自聚焦（批量）：split={args.split}  样本数={len(rows)}")

    agg = defaultdict(list)
    rows_out = []
    first_export = None  # (raw, a2, a3, comp_full) 供首样本 mat 导出

    for i, r in enumerate(rows):
        raw = loadmat(r["input_path"])["input_defocus"]
        clean = load_clean(r)
        a2, a3, a2_grid, E_grid = estimate_alpha(raw)

        a = np.zeros(6)
        a[0], a[1] = a2, a3
        comp_quad = apply_phase_compensation(raw, a, axis=1, n_orders=1)  # 只二次项，与经典法/RAFnet 同口径
        c = corr_with_clean(comp_quad, clean)

        strength = r["defocus_strength"]
        agg[strength].append(c)
        rows_out.append({
            "sample_id": r["sample_id"], "strength": strength,
            "corr_with_clean": round(c, 6),
            "alpha2_est": round(a2, 6), "alpha3_est": round(a3, 6),
        })
        if i == 0:
            first_export = (raw, a, comp_quad, a2_grid, E_grid)
        if (i + 1) % 20 == 0:
            print(f"  已处理 {i + 1}/{len(rows)} ...", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print(f"已保存逐样本结果: {args.out}\n")

    # 汇总表
    print(f"{'强度':8s} | {'corr(最小熵)':>12s} | {'样本数':>6s}")
    print("-" * 32)
    for s in ["weak", "medium", "strong"]:
        if agg[s]:
            print(f"{s:8s} | {np.mean(agg[s]):12.4f} | {len(agg[s]):6d}")
    all_c = [c for s in agg for c in agg[s]]
    print("-" * 32)
    print(f"{'总体':8s} | {np.mean(all_c):12.4f} | {len(all_c):6d}")

    # 首样本 mat 导出（compare_baselines.py 单样本可视化用；用 α₂+α₃ 全补偿，与原单样本版一致）
    if first_export is not None:
        raw0, a0, comp0, a2_grid, E_grid = first_export
        out_mat = Path("data/matlab_autofocus_result.mat")
        savemat(out_mat, {
            "img_comp_matlab": np.asarray(comp0, dtype=np.complex64),
            "alpha_opt": np.array([a0[0], a0[1]]),
            "input_defocus": np.asarray(raw0, dtype=np.complex64),
            "a2_grid": a2_grid,
            "E_grid": E_grid,
        })
        print(f"首样本最小熵结果已导出 -> {out_mat}  (α₂={a0[0]:.4f}, α₃={a0[1]:.4f})")


if __name__ == "__main__":
    main()
