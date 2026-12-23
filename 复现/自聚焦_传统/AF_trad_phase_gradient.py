#!/usr/bin/env python3
"""
AF_trad_phase_gradient.py — 经典相位梯度自聚焦基线（简化 map-drift / 相位梯度法）

用途：作为「传统方法」基线，与深度学习模型 RAFnet 对比（传统 vs DL vs 真值 vs 散焦原图）。

方法（仅估计二次项，与 RAFnet 的 n_orders=1 补偿口径一致）：
  散焦模型  I_defocus = IFFT_az( FFT_az(I_clean) · exp(+jφ(u)) )，φ(u)=α₂(2πu)²+…
  故        FFT(I_defocus)[u] = FFT(I_clean)[u] · exp(+jφ(u))
  相邻方位频点做谱相关、跨 range 平均：
      G(u) = mean_range( X[u]·conj(X[u-1]) ) ≈ |clean谱|² · exp(+j·dφ/du)
  其中相位梯度  dφ/du = 8π²·α₂·u，对 G(u) 的相位拟合斜率 slope，得
      α₂ = slope · n_az / (8π²)

  → 这是自聚焦里「相位梯度/谱相关」的经典做法，只用十几行 numpy、无需训练、无需数据。

输出：
  data/classical_baseline_results.csv  （逐样本，字段对齐 data/evaluation_results.csv）
  控制台：按强度 + 总体的熵/对比度/相关，以及与散焦原图、真值、RAFnet 的对照。
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.append(str(Path(__file__).parent / "python"))
from datasets.sar_autofocus_dataset import SARAutofocusDataset
from phase_error import apply_phase_compensation


# ---------- 指标（与 evaluate_model.py / compare_baselines.py 口径一致） ----------
def calculate_entropy(img: np.ndarray) -> float:
    amp = np.abs(img)
    amp = amp / (np.sum(amp) + 1e-12)
    return float(-np.sum(amp * np.log2(amp + 1e-12)))


def calculate_contrast(img: np.ndarray) -> float:
    amp = np.abs(img)
    return float(np.std(amp) / (np.mean(amp) + 1e-8))


def calculate_correlation(img1: np.ndarray, img2: np.ndarray) -> float:
    return float(np.corrcoef(np.abs(img1).ravel(), np.abs(img2).ravel())[0, 1])


# ---------- 经典相位梯度 α₂ 估计 ----------
def estimate_alpha2(img: np.ndarray, axis: int = 1) -> float:
    """相位梯度法估计二次项系数 α₂（只二次项，对应 n_orders=1 的补偿口径）。

    两个已知近似（方法固有，非实现错误）：
      1. 假设干净谱的相位梯度沿 range 平均后趋近 0，真实 SAR 场景不严格成立；
      2. 相邻频点谱相关在 Nyquist(u=±0.5) 处存在 roll 断点，用 keep(|u|<0.45) 掩掉。
    """
    n_az = img.shape[axis]
    X = np.fft.fft(img, axis=axis)
    G = np.mean(X * np.conj(np.roll(X, 1, axis=axis)), axis=1 - axis)
    dphi = np.unwrap(np.angle(G))
    u = np.fft.fftfreq(n_az, d=1.0)
    keep = np.abs(u) < 0.45          # 避开 u=±0.5 边界与 roll 断点
    slope = np.polyfit(u[keep], dphi[keep], 1)[0]
    return float(slope * n_az / (8.0 * np.pi ** 2))


def load_clean(r: dict) -> np.ndarray:
    cm = loadmat(r["clean_path"])
    return cm["roi_complex"] if "roi_complex" in cm else next(
        v for k, v in cm.items() if not k.startswith("__") and isinstance(v, np.ndarray) and np.iscomplexobj(v))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("data/sim/defocus/unified/manifest.csv"))
    p.add_argument("--split", type=str, default="test", help="用哪个 split（走 manifest 的 split 列）")
    p.add_argument("--axis", type=int, default=1, choices=[0, 1], help="方位向轴（1=W 轴，与数据生成一致）")
    p.add_argument("--out", type=Path, default=Path("data/classical_baseline_results.csv"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ds = SARAutofocusDataset(args.manifest, split=args.split, normalize=False)
    print(f"经典相位梯度自聚焦：split={args.split}  样本数={len(ds)}")

    agg = defaultdict(lambda: defaultdict(list))
    rows_out = []
    for r in ds.rows:
        raw = loadmat(r["input_path"])["input_defocus"]
        clean = load_clean(r)
        strength = r["defocus_strength"]

        a2 = estimate_alpha2(raw, axis=args.axis)
        alpha_est = np.zeros(6, dtype=np.float64)
        alpha_est[0] = a2
        comp = apply_phase_compensation(raw, alpha_est, axis=args.axis, n_orders=1)

        ent_def = calculate_entropy(raw)
        ent_comp = calculate_entropy(comp)
        con_def = calculate_contrast(raw)
        con_comp = calculate_contrast(comp)
        corr_comp = calculate_correlation(comp, clean)

        agg[strength]["ent_def"].append(ent_def); agg[strength]["ent_comp"].append(ent_comp)
        agg[strength]["con_def"].append(con_def); agg[strength]["con_comp"].append(con_comp)
        agg[strength]["corr"].append(corr_comp)

        rows_out.append({
            "sample_id": r["sample_id"], "strength": strength,
            "entropy_defocus": round(ent_def, 4), "entropy_classical": round(ent_comp, 4),
            "contrast_defocus": round(con_def, 4), "contrast_classical": round(con_comp, 4),
            "corr_with_clean": round(corr_comp, 6),
            "alpha2_est": round(a2, 6),
        })

    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader(); w.writerows(rows_out)
    print(f"已保存逐样本结果: {args.out}\n")

    # 汇总表
    print(f"{'强度':8s} | {'熵 base→经典':18s} | {'对比度 base→经典':20s} | {'corr(经典)':>10s}")
    print("-" * 66)
    for s in ["weak", "medium", "strong"]:
        g = agg[s]
        m = lambda k: np.mean(g[k])
        print(f"{s:8s} | {m('ent_def'):.4f} → {m('ent_comp'):.4f}    | "
              f"{m('con_def'):.4f} → {m('con_comp'):.4f}       | {m('corr'):10.4f}")
    all_c = [c for s in agg for c in agg[s]["corr"]]
    print("-" * 66)
    print(f"{'总体':8s} | {'':18s} | {'':20s} | {np.mean(all_c):10.4f}")
    print("\n对照（test=ROI_1 总体 corr）：散焦原图 0.657 / RAFnet 0.568 / 真值α₂ 0.976 / 全6阶 1.000")


if __name__ == "__main__":
    main()
