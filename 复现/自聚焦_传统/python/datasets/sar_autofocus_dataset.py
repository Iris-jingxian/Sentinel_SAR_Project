import csv
import json
from pathlib import Path
from typing import Optional
import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset


def _load_complex(path: Path) -> np.ndarray:
    mat = loadmat(path, squeeze_me=True)
    key = next(
        k for k, v in mat.items()
        if not k.startswith("__") and isinstance(v, np.ndarray) and np.iscomplexobj(v)
    )
    return np.asarray(mat[key])


def _load_alpha(path: Path) -> np.ndarray:
    mat = loadmat(path, squeeze_me=True)
    return np.asarray(mat["alpha"], dtype=np.float32).ravel()


def _decimate_range(x: np.ndarray, factor: int) -> np.ndarray:
    """沿 range 轴(axis 0)平均下采样 factor 倍。

    散焦相位 φ(u) 只沿方位向、与 range 无关（I_defocus = IFFT_az(FFT_az(I_clean)·e^{jφ})），
    所以对 range 求平均是线性、合法的降噪——不损失任何 α₂ 信息，只是把 H 砍成 H/factor，
    从而把模型中间激活（∝H）也砍掉 factor 倍内存，绕开本机 commit 耗尽导致的 native 崩溃。
    """
    h = x.shape[0]
    h2 = h - (h % factor)
    return x[:h2].reshape(h2 // factor, factor, x.shape[1]).mean(axis=1)


class SARAutofocusDataset(Dataset):
    """自聚焦数据集。

    每个样本返回 (输入散焦图, 干净原图标签, 相位误差系数 alpha)：
      - 输入: 散焦复图像 I_defocus 的 [实部, 虚部]，shape (2, H, W)
      - 标签(原图): 干净复图像 I_clean 的 [实部, 虚部]，shape (2, H, W)，与输入同尺度归一化
      - alpha: 相位误差系数 (K,)，K = order - 1

    split 过滤优先级：
      1) 若提供 split_json，按其中 split 的 scene_id 列表过滤（场景级划分）；
      2) 否则按 manifest 的 ``split`` 列过滤（make_defocus_dataset.py --split-json 已填好）。
    """

    def __init__(
        self,
        manifest: Path,
        split: Optional[str] = None,
        root: Path = Path("."),
        split_json: Optional[Path] = None,
        normalize: bool = True,
        input_domain: str = "spatial",
        azimuth_axis: int = 1,
	range_stride: int = 1,
       ):
        self.root = Path(root)
        self.normalize = normalize
        self.input_domain = input_domain
        self.azimuth_axis = azimuth_axis
        
        # === 新增下面这两行 ===
        self.range_stride = int(range_stride)
        assert self.range_stride >= 1
        # ====================

        with Path(manifest).open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))

        if split is not None:
            if split_json is not None:
                spec = json.loads(Path(split_json).read_text(encoding="utf-8"))
                # split_json 既支持「场景级」scene_id 列表，也支持「样本级」sample_id 列表；
                # 两者命名空间不重叠（sample_id = scene_id + "_NNNN"），用同一个 id 集合按任一列匹配即可。
                ids = {x["sample_id"] if isinstance(x, dict) and "sample_id" in x
                       else x["scene_id"] if isinstance(x, dict) and "scene_id" in x
                       else x
                       for x in spec.get(split, [])}
                rows = [r for r in rows if r["scene_id"] in ids or r["sample_id"] in ids]
            else:
                rows = [r for r in rows if r.get("split", "") == split]

        assert rows, f"split={split} 无样本"
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        ip = Path(r["input_path"]); ip = ip if ip.is_absolute() else self.root / ip
        lp = Path(r["label_path"]); lp = lp if lp.is_absolute() else self.root / lp

        # 1. 输入：散焦复图像
        img = _load_complex(ip)

               # 2. 标签：干净原图（与输入同尺度归一化，保证图像域监督 / 可视化可比）
        clean = _load_complex(Path(r["clean_path"])) if r.get("clean_path") else None
        if clean is None:
            clean = np.zeros_like(img)

        s = self.range_stride
        if s > 1:
            range_axis = 1 - self.azimuth_axis
            idx = np.arange(0, img.shape[range_axis], s)
            img = np.take(img, idx, axis=range_axis)
            clean = np.take(clean, idx, axis=range_axis)
        # ----------------------------

        if self.normalize:
            scale = float(np.max(np.abs(img))) + 1e-8
            img = img / scale
            clean = clean / scale

        # 频域输入：沿方位向 FFT，把二次相位 φ(u)=α₂(2πu)² 的曲率（符号+幅值）直接暴露给模型。
        # 用 numpy 做（不进 autograd），绕开 torch.fft 在 CPU 大张量反向时的 access violation。
        if self.input_domain == "spectral":
            X = np.fft.fft(img, axis=self.azimuth_axis)
            X[..., 0] = 0.0                     # 去直流（u=0 相位恒 0、量级极大，不含 α₂ 信息）
            s = float(np.max(np.abs(X))) + 1e-8
            img = X / s

        # 3. 相位误差系数 alpha
        alpha = _load_alpha(lp)

        # 拆分实部虚部 -> (2, H, W)
        x_defocus = np.stack([img.real, img.imag], axis=0).astype(np.float32)
        x_clean = np.stack([clean.real, clean.imag], axis=0).astype(np.float32)

        return torch.from_numpy(x_defocus), torch.from_numpy(x_clean), torch.from_numpy(alpha)
