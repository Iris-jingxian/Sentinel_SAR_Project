#!/usr/bin/env python3
"""AF_trad_plot.py — 传统自聚焦结果对比可视化（真值 / 散焦 / 相位梯度 / 最小熵）。

读取本目录下：
  data/sim/defocus/unified/sim_phase_ROI_1_complex/clean.mat  真值 roi_complex
  data/matlab_input_raw.mat                                   散焦 input_defocus
  data/matlab_autofocus_result.mat                            MATLAB 最小熵结果
  data/classical_baseline_results.csv                         相位梯度 alpha2_est
输出：
  传统自聚焦对比.png
"""
from pathlib import Path
import csv
import sys

import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE / "python"))
from phase_error import apply_phase_compensation  # noqa: E402


def _db(img: np.ndarray) -> np.ndarray:
    amp = np.abs(img)
    return 20.0 * np.log10(amp / (amp.max() + 1e-12) + 1e-12)


def main() -> None:
    clean_path = DATA / "sim/defocus/unified/sim_phase_ROI_1_complex/clean.mat"
    raw_path = DATA / "matlab_input_raw.mat"
    me_path = DATA / "matlab_autofocus_result.mat"
    csv_path = DATA / "classical_baseline_results.csv"
    for p in (clean_path, raw_path, csv_path):
        if not p.is_file():
            raise SystemExit(f"缺少输入文件: {p}")
    if not me_path.is_file():
        raise SystemExit(f"缺少 {me_path}，请先运行 matlab -batch \"run('AF_trad_min_entropy.m')\"")

    clean = sio.loadmat(clean_path)["roi_complex"]
    raw = sio.loadmat(raw_path)["input_defocus"]
    restored_me = sio.loadmat(me_path)["img_comp_matlab"]

    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        row = next(csv.DictReader(f))
    alpha = np.zeros(6, dtype=np.float64)
    alpha[0] = float(row["alpha2_est"])
    restored_pg = apply_phase_compensation(raw, alpha, axis=1, n_orders=1)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    panels = [
        (clean, "1. Clean (GT)"),
        (raw, "2. Defocused input"),
        (restored_pg, "3. Phase gradient"),
        (restored_me, "4. Min-entropy (MATLAB)"),
    ]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(_db(img), cmap="gray", vmin=-40, vmax=0)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    out = HERE / "传统自聚焦对比.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
