"""Cross-check RD results and summarize the fixed and randomized weak-target tests."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent/'结果'
def read(name):
    return np.genfromtxt(out/(name+'.csv'),delimiter=',',names=True)
mat=read('rd_points')
py=read('py_rd_points')
a=read('rd_profile')
b=read('py_rd_profile')
ref=loadmat(out/'rd_overview.mat')
z=ref['overview']
other=loadmat(out/'py_rd_overview.mat')['overview']
assert len(mat)==len(py)==6
assert all(np.array_equal(mat[k],py[k]) for k in ('row','col'))
diff=np.array([np.max(abs(mat[k]-py[k])) for k in ['range_width_px','az_width_px']]+
              [np.max(abs(a[k]-b[k])) for k in ['range','azimuth']]+[np.max(abs(z-other))])
assert np.max(diff)<1e-6
np.savetxt(out/'rd_difference.csv',diff[None],delimiter=',',comments='',
           header='width_range_px,width_azimuth_px,profile_range,profile_azimuth,overview')
fig=plt.figure(figsize=(10,4.6),layout='constrained')
g=fig.add_gridspec(2,2,width_ratios=[1.05,1])
ax=fig.add_subplot(g[:,0])
dr=float(ref['dR'].item()); da=float(ref['dA'].item())
ext=[-512.5*da,511.5*da,1023.5*dr,-1024.5*dr]
im=ax.imshow(20*np.log10(np.maximum(z,1e-7)),extent=ext,aspect='auto',cmap='gray',vmin=-55,vmax=0)
ax.set(xlim=(-1700,1700),ylim=(950,-950),xlabel='Azimuth (m)',ylabel='Slant range offset (m)')
for t in mat[1:]:
    u,v=t['az_m'],t['range_m']
    ax.scatter(u,v,s=230,facecolors='none',edgecolors='#4de2ca',lw=1)
    ax.text(u+95,v-65,'P%d'%t['id'],color='#82ffe3',fontsize=10)
fig.colorbar(im,ax=ax,orientation='horizontal',shrink=.75,pad=.04,label='Relative amplitude (dB)')
for j,k in enumerate(['range','azimuth']):
    ax=fig.add_subplot(g[j,1])
    ax.plot(a['offset'],a[k],'.-',color='#007668',label='MATLAB')
    ax.plot(b['offset'],b[k],':',color='#e99748',label='Python')
    ax.axhline(1/np.sqrt(2),ls='--',color='#899399',lw=1)
    ax.set(xlim=(-13,13),xlabel=k.capitalize()+' offset (px)',ylabel='Amplitude')
    ax.grid(alpha=.18);ax.legend(fontsize=8)
fig.savefig(out/'rd.png',dpi=200);plt.close(fig)
rows=[]
for file in ['weak_cases','additional36']:
    data=list(csv.DictReader((out/(file+'.csv')).open(encoding='utf-8-sig')))
    for method in dict.fromkeys(t['method'] for t in data):
        part=[t for t in data if t['method']==method]
        assert len(part)==(72 if file=='weak_cases' else 36)
        rows.append([file,method,len(part)]+[sum(int(t[k]) for t in part) for k in
            ('detected','detection_and_amp_pass','new_off_target_peaks')])
with (out/'weak_all.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['dataset','method','cases','detected','passed','new_peaks']);w.writerows(rows)
