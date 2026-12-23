# -*- coding: utf-8 -*-
"""
在 ROI_1/2/3 上复用训练集的 ca（同一套多项式相位系数）人为加相位误差，
再用 best_valid_42 权重恢复，输出「原始真值 / 加误差 / 恢复」三联对比。

说明：
- 不修改任何原有代码，本脚本独立运行。
- ca 取自 train16k.h5（与本次训练输入同源）；cr 保持 0，与原始数据一致。
- ROI 为 512x512，取中心 256x256 以匹配模型输入。
- 假设 ROI 的 dim0 为方位向（与 dataset 中 SI=(Na,Nr,2) 一致）。
- xa 必须用 '2fftfreq'，与 train.py:88 保持一致，否则相位基错位。
"""

import os

import h5py
import numpy as np
import scipy.io as sio
import torch as th
import torchbox as tb
import torchsar as ts
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse

from AF_rafnet import RAFnet

# 测试轮次编号：用于区分不同权重的评估结果（output 命名 ROI{r}_test{N}_{weak,mid,strong}.png）
_ap = argparse.ArgumentParser()
_ap.add_argument('--run', type=int, default=2, help='测试轮次编号，如 1=ep46旧权重, 2=ep42新权重')
RUN = _ap.parse_args().run

FT = True
N = 256
DEV = 'cuda:0' if th.cuda.is_available() else 'cpu'
OUT = './输出'
CKPT = './权重/AF_best_valid_42.pth.tar'

os.makedirs(OUT, exist_ok=True)

# ---------------- 模型 ----------------
modelcfg = tb.loadyaml('./AF_rafnet.yaml')
xa = ts.ppeaxis(N, norm=True, shift=FT, mode='2fftfreq')
net = RAFnet(N, 1, Mas=modelcfg['Mas'], lpaf=modelcfg['lpaf'], xa=xa, ftshift=FT, seed=2020)
net.load_state_dict(th.load(CKPT, map_location=DEV)['network'])
net.to(DEV).eval()

ent_func = tb.EntropyLoss('natural', cdim=-1, dim=(1, 2), reduction='mean')
cts_func = tb.ContrastLoss('way1', cdim=-1, dim=(1, 2), reduction='mean')

# ---------------- 从训练集取 ca ----------------
with h5py.File('../数据/AF_ca_pool.h5', 'r') as f:
    ca_pool = f['ca'][:]
ca_norm = np.linalg.norm(ca_pool, axis=1)

ca_rows = []
for q, label in zip([25, 50, 75], ['weak', 'mid', 'strong']):
    target = np.percentile(ca_norm, q)
    idx = int(np.argmin(np.abs(ca_norm - target)))
    ca_rows.append((idx, ca_pool[idx], label))

print('=== selected ca rows from AF_ca_pool.h5 (index, strength, coeffs) ===')
for ci, ca, label in ca_rows:
    print('  train[%d] %-6s:' % (ci, label), np.round(ca, 2).tolist())
print()


def crop_center(img, n=N):
    c = img.shape[0] // 2
    return img[c - n // 2:c + n // 2, c - n // 2:c + n // 2]


def to_tensor(img):
    si = np.stack((img.real, img.imag), axis=-1)
    return th.tensor(si[None], dtype=th.float32)


def save_triplet(x0, xd, xr, tag, vals):
    a = x0.pow(2).sum(-1).sqrt()[0].numpy()
    b = xd.pow(2).sum(-1).sqrt()[0].numpy()
    c = xr.pow(2).sum(-1).sqrt()[0].numpy()
    lo, hi = np.percentile(np.concatenate([a.ravel(), b.ravel(), c.ravel()]), [0.5, 99.5])
    e0, ed, er, c0, cd, cr = vals

    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.8))
    for ax, img, title in zip(
        axs, [a, b, c],
        ['Original (GT)  ENT=%.4f CTS=%.4f' % (e0, c0),
         'Defocused (ca applied)  ENT=%.4f CTS=%.4f' % (ed, cd),
         'RAFnet restored  ENT=%.4f CTS=%.4f' % (er, cr)]):
        ax.imshow(img, cmap='gray', vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=9)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, tag + '.png'), dpi=150)
    plt.close(fig)


rows = []
for ri in [1, 2, 3]:
    img = sio.loadmat('../数据/自聚焦_ROI/ROI_%d_complex.mat' % ri)['roi_complex']
    x0 = to_tensor(crop_center(img))

    for ci, ca, strength in ca_rows:
        ca_t = th.tensor(ca[None], dtype=th.float32)
        pa = ts.polype(ca_t, xa)
        xd = ts.defocus(x0.clone(), pa, None, isfft=True, ftshift=FT)

        with th.no_grad():
            xr, _, _ = net.forward(xd.to(DEV))
        xr = xr.cpu()

        e0, ed, er = ent_func(x0).item(), ent_func(xd).item(), ent_func(xr).item()
        c0, cd, cr = cts_func(x0).item(), cts_func(xd).item(), cts_func(xr).item()
        re = (ed - er) / (ed - e0) if abs(ed - e0) > 1e-6 else float('nan')
        rc = (cr - cd) / (c0 - cd) if abs(c0 - cd) > 1e-6 else float('nan')

        tag = 'ROI%d_test%d_%s' % (ri, RUN, strength)
        save_triplet(x0, xd, xr, tag, (e0, ed, er, c0, cd, cr))

        rows.append((tag, e0, ed, er, c0, cd, cr, re, rc))
        print('%-18s ENT %.4f -> %.4f -> %.4f (recover %.1f%%) | CTS %.4f -> %.4f -> %.4f (recover %.1f%%)'
              % (tag, e0, ed, er, 100 * re, c0, cd, cr, 100 * rc))

with open(os.path.join(OUT, 'summary_test%d.txt' % RUN), 'w', encoding='utf-8') as f:
    f.write('tag,ENT_gt,ENT_defocus,ENT_restored,CTS_gt,CTS_defocus,CTS_restored,ENT_recover%%,CTS_recover%%\n')
    for r in rows:
        f.write('%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f,%.1f\n'
                % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], 100 * r[7], 100 * r[8]))

import statistics
print('\n=== mean over %d samples ===' % len(rows))
print('ENT recover: %.1f%%' % (100 * statistics.mean([r[7] for r in rows])))
print('CTS recover: %.1f%%' % (100 * statistics.mean([r[8] for r in rows])))
print('results saved to', OUT)
