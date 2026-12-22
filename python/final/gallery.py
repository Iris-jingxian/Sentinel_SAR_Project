from pathlib import Path
from scipy.io import loadmat
import json,base64,csv
import numpy as np
b=Path(__file__).resolve().parents[2]
h=b/'results/final'
def rows(path):
    return list(csv.DictReader(path.open(encoding='utf-8-sig')))
def encode(x,peak=None):
    a=abs(x)
    db=20*np.log10(np.maximum(a/(peak or np.max(a)),.0001))
    return base64.b64encode(np.uint16(np.clip(np.rint((db+80)*(65535/80)),0,65535)).astype('<u2').tobytes()).decode()
def peak(x):
    return list(map(int,np.unravel_index(abs(x).argmax(),x.shape)))
def pair(label,l,r,stats,note):
    return dict(label=label,left=l,right=r,stats=stats,note=note)
sets=[[],[],[]]
reg=rows(h/'registration.csv')
for pulse in [10000,19139,28000,'old']:
    d=loadmat(h/f'pair_{pulse}.mat')
    data={'官方 SLC':encode(d['slc']),'亚像素配准':encode(d['roi_complex']),'整像素配准':encode(d['unshifted'])}
    pairs=[]
    for stage,n in [('subpixel','亚像素配准'),('integer','整像素配准')]:
        r=next(r for r in reg if r['pulse']==str(pulse) and r['method']==stage)
        info=[['幅度相关系数',f"{float(r['full']):.4f}"],['留出行相关系数',f"{float(r['bottom']):.4f}"],['参考起点 · 行，列',r['row']+', '+r['col']],['距离向精调',f"{float(r['shift_c']):+.3f} px"]]
        pairs.append(pair(n,n,'官方 SLC',info,'前 240 行估计位移，最后 240 行复核。横向为距离，纵向为方位。图像来自同一段 VH 观测。'))
    if pulse=='old':pairs.reverse()
    sets[0].append(dict(name=('原方案 · 19139' if pulse=='old' else '起始脉冲 '+str(pulse)),data=data,pairs=pairs,center=[255,255],peak=peak(d['slc']),dyn=36))
for i in [2,1,3]:
    z=loadmat(b/f'data/ROIs/ROI_{i}_complex.mat')['roi_complex']
    sv=loadmat(b/f'results/lin_sidelobe/roi{i}_local/sva.mat')['sva_complex']
    cnn=loadmat(b/f'results/guo_sar/roi{i}_mask.mat')['network_complex']
    data={n:encode(a,abs(z).max()) for n,a in [('输入影像',z),('SVA',sv),('MaskCNN',cnn)]}
    pairs=[]
    for n in ['MaskCNN','SVA']:
        r=next(r for r in rows(b/'results/guo_sar/roi.csv') if r['roi']==str(i) and r['method']==n)
        info=[[k,f"{float(r[key]):.3f}"+unit] for k,key,unit in [('亮像素保留率','bright_kept_pct','%'),('峰值变化','peak_db',' dB'),('幅度 NRMSE','amp_nrmse',''),('能量变化','energy_db',' dB')]]
        pairs.append(pair(n,'输入影像',n,info,'以输入峰值的 10% 为亮像素阈值。保留率衡量强散射结构的变化，不能代替点目标旁瓣指标。'))
    sets[1].append(dict(name=f'实测 ROI {i}',data=data,pairs=pairs,center=peak(z),peak=peak(z),dyn={1:32,2:46,3:55}[i]))
for kind in ['pair','single']:
    d=loadmat(h/f'{kind}_test.mat')
    data={n:encode(d[k],1.) for k,n in zip(['Original','SVA','MaskCNN','PointFit'],['输入','SVA','MaskCNN','点响应拟合'])}
    pairs=[]
    for k,n in [('PointFit','点响应拟合'),('MaskCNN','MaskCNN'),('SVA','SVA')]:
        if kind=='pair':
            r=next(r for r in rows(h/'summary.csv') if r['dataset']=='fixed' and r['method']==k)
            info=[['目标间距','6 px'],['弱目标电平','−20 dB'],['固定组通过',r['passed']+' / 72'],['固定组新增峰',r['new_peaks']]]
            note='弱目标在第 257 行、第 263 列。通过要求检出弱峰，且中心幅度误差不超过 3 dB。统计取自 72 组仿真。'
        else:
            q=[r for r in rows(h/'single.csv') if r['method']==k]
            info=[['方位 PSLR',f"{float(q[0]['pslr_db']):.2f} dB"],['距离 PSLR',f"{float(q[1]['pslr_db']):.2f} dB"],['方位主瓣宽度',f"{float(q[0]['width_3db_px']):.3f} px"],['距离主瓣宽度',f"{float(q[1]['width_3db_px']):.3f} px"]]
            note='理想矩形频谱，四倍过采样。极低的数值反映匹配模型下的计算精度，−240 dB 为显示下限。'
        pairs.append(pair(n,'输入',n,info,note))
    sets[2].append(dict(name='相邻强弱目标' if kind=='pair' else '单点目标',data=data,pairs=pairs,center=peak(d['Original']),peak=peak(d['Original']),dyn=52))
template=(b/'gui/view.html').read_text(encoding='utf-8-sig')
(b/'影像对读.html').write_text(template.replace('__DATA__',json.dumps(sets,ensure_ascii=False)),encoding='utf8')
