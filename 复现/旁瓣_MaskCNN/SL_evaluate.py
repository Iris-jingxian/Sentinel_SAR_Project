"""Run after merging the new files into the B group repository."""
import argparse, json, sys
import SL_fusion
from pathlib import Path
import numpy as np
import scipy
from scipy.io import loadmat, savemat
import torch
from SL_train import profiles, OUT, WEIGHTS
ROOT = Path(__file__).resolve().parents[1]
from SL_adapter import load_cpu_model, predict_complex, robust_line
parser=argparse.ArgumentParser()
parser.add_argument('--repo', type=Path, default=ROOT, help='Original project root')
args=parser.parse_args()
repo=args.repo.resolve()
sys.path.insert(0,str(repo/'旁瓣_SVA'))
import SL_run_sidelobe_eval as lin
from SL_cpu_sidelobe_infer import CPUModel, load_complex, sha256
import matplotlib.pyplot as plt
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
full=CPUModel(WEIGHTS/'SL_maskcnn_rsva.pth',Path(__file__).with_name('SL_adapter.py'))
abl=load_cpu_model(WEIGHTS/'SL_maskcnn_no_rsva.pth')

def synthetic(x):
    methods=dict(Original=x,SVA=lin.sva2d(x,lin.K),
                RSVA=robust_line(robust_line(x,4).T,4).T,
                NoRSVA=predict_complex(abl,x,lin.K),
                MaskCNN=predict_complex(full.model,x,lin.K))

    methods['Fusion']=SL_fusion.combine(x,methods['MaskCNN'],methods['RSVA'])
    return methods

def test_set():
    f,a,b=profiles(768,7703)
    rows=[]
    with torch.no_grad():
        for name,model in [('Original',None),('NoRSVA',abl),('MaskCNN',full.model)]:
            pred=a if model is None else a*model(f)
            err=(pred-b)[:,4:-4].numpy()
            truth=b[:,4:-4].numpy()
            rows.append(dict(method=name,profiles=len(err),centres=err.size,
                    mse=np.mean(err**2),mae=np.mean(abs(err)),
                    high_mse=np.mean(err[truth>.3]**2),low_mse=np.mean(err[truth<=.3]**2)))
    lin.csv_write(OUT/'independent.csv',rows)
    fig,ax=plt.subplots(figsize=(7,3.3),layout='constrained')
    for stem,color,label in [('SL_maskcnn_rsva','#007668','MaskCNN'),('SL_maskcnn_no_rsva','#ad5219','No RSVA')]:
        d=np.genfromtxt(OUT/(stem+'.csv'),delimiter=',',names=True)
        for col,style in [('train','--'),('validation','-')]:
            ax.semilogy(d['epoch'],d[col],style,color=color,label=label+' / '+col)
        j=d['validation'].argmin()
        ax.scatter(j+1,d['validation'][j],color=color,s=20)
        assert torch.load(WEIGHTS/(stem+'.pth'),map_location='cpu',weights_only=True)['epoch']==j+1
    ax.set(xlabel='Epoch',ylabel='Weighted loss',xticks=[1,5,10,15,20,25,30])
    ax.legend(ncol=2,fontsize=8);ax.grid(alpha=.2)
    fig.savefig(OUT/'training.png',dpi=180);plt.close(fig)

def point():
    centre=(255.25,256.35)
    x=lin.psf(centre,phase=.7)
    rc=np.unravel_index(abs(x).argmax(),x.shape)
    gates=[(int(np.ceil(c-4)),int(np.floor(c+4))) for c in centre]
    methods=synthetic(x)
    lin.csv_write(OUT/'point.csv',lin.metrics(methods,rc,gates,lin.SPAN))
    shown={n:methods[n] for n in ('Original','SVA','MaskCNN','Fusion')}
    lin.plot_images(shown,OUT/'point_images.png',rc,half=28)
    lin.plot_profiles(shown,rc,gates,OUT/'point_profiles.png')
    savemat(OUT/'point_mask.mat',dict(original_complex=x,network_complex=methods['MaskCNN'],fusion_complex=methods['Fusion']),do_compression=True)

def weak():
    strong=(256,256)
    base=lin.psf(strong)
    rows=[]
    for axis,name in enumerate(('azimuth','range')):
        for sep in (6,10,14):
            for level in (-15,-20,-25,-30):
                for angle in (0,90,180):
                    phi=np.deg2rad(angle)
                    loc=list(strong);loc[axis]+=sep;loc=tuple(loc)
                    amp=10**(level/20)
                    x=base+lin.psf(loc,amp=amp,phase=phi)
                    methods=synthetic(x)
                    rows+=lin.weak_metrics(x,methods,strong,loc,amp,phi,level,name,sep)
                    if (axis,sep,level,angle)==(1,6,-20,0):
                        fig,ax=plt.subplots(figsize=(7,3.4),layout='constrained')
                        for m in ('Original','SVA','MaskCNN','Fusion'):
                            ax.plot(np.arange(-20,21),lin.db20(abs(methods[m][256,236:277])),'.-',label=m)
                        ax.scatter([6],[-20],marker='x',color='black',label='Weak truth',zorder=5)
                        ax.set(xlabel='Range offset (px)',ylabel='Amplitude (dB)',ylim=(-65,3))
                        ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2)
                        fig.savefig(OUT/'weak.png',dpi=180);plt.close(fig)
        print(name,'done',flush=True)
    lin.csv_write(OUT/'weak_cases.csv',rows)
    summary=[]
    for m in methods:
        sub=[v for v in rows if v['method']==m]
        assert len(sub)==72
        summary.append(dict(method=m,cases=len(sub),detected=sum(v['detected'] for v in sub),
            passed=sum(v['detection_and_amp_pass'] for v in sub),
            median_error_db=np.median([abs(v['weak_center_error_db']) for v in sub]),
            cases_new=sum(v['new_off_target_peaks']>0 for v in sub),
            new_peaks=sum(v['new_off_target_peaks'] for v in sub)))
    lin.csv_write(OUT/'weak.csv',summary)

def roi():
    combined=CPUModel(WEIGHTS/'SL_maskcnn_rsva.pth',Path(__file__).with_name('SL_fusion.py'))
    params=loadmat(repo/'数据/slc_params.mat',simplify_cells=True)['params']
    rows=[]; inventory=[]
    for i in range(1,4):
        path=repo/'数据'/'旁瓣_ROI'/f'ROI_{i}_complex.mat'
        raw=loadmat(path)['roi_complex']
        x=load_complex(path,'roi_complex')
        assert x.shape==(512,512) and abs(x).max()>0
        a=abs(x); rc=np.unravel_index(a.argmax(),a.shape)
        inventory.append(dict(roi=i,file=path.name,sha256=sha256(path),dtype=str(raw.dtype),
            rows=x.shape[0],cols=x.shape[1],peak_row_1=rc[0]+1,peak_col_1=rc[1]+1,
            peak=a[rc],zeros=np.sum(a==0),mean=a.mean(),rms=np.sqrt(np.mean(a*a))))
        y,elapsed=full.predict(x)
        assert np.max(abs(y-predict_complex(full.model,x,block=37)))/a.max()<1e-5
        savemat(OUT/f'roi{i}_mask.mat',dict(original_complex=x,network_complex=y,row_axis='azimuth',
                input_sha256=sha256(path),step=[1,1]),do_compression=True)
        assert np.array_equal(loadmat(OUT/f'roi{i}_mask.mat')['network_complex'],y)
        methods=dict(Original=x,SVA=lin.sva2d(x),MaskCNN=y)
        methods['Fusion'],tf=combined.predict(x)
        lin.plot_images(methods,OUT/f'roi{i}.png')
        if i==2:
            r,c=np.unravel_index(a[40:-40,40:-40].argmax(),a[40:-40,40:-40].shape)
            r+=40;c+=40
            lin.plot_images(methods,OUT/'roi2_detail.png',(r,c))
            fig,axs=plt.subplots(1,2,figsize=(9,3.3),layout='constrained',sharey=True)
            for j,ax in enumerate(axs):
                for name,z in methods.items():
                    ax.plot(np.arange(-40,41),lin.db20(abs(lin.profile(z,(r,c),40,j))/a[r,c]),label=name,lw=1.15)
                ax.set(xlabel=['Azimuth offset (px)','Range offset (px)'][j],ylim=(-60,3))
                ax.grid(alpha=.2)
            axs[0].set_ylabel('Amplitude (dB)');axs[1].legend(fontsize=8)
            fig.savefig(OUT/'roi2_profiles.png',dpi=180);plt.close(fig)
        for name,z in methods.items():
            b=abs(z); bright=a>=.1*a.max(); mask=bright&(b>0)
            rows.append(dict(roi=i,method=name,energy_db=10*np.log10(np.sum(b*b)/np.sum(a*a)),
                peak_db=lin.db20(b[rc]/a[rc]),amp_nrmse=np.linalg.norm(b-a)/np.linalg.norm(a),
                phase_rms_deg=np.sqrt(np.mean(np.angle(z[mask]*x[mask].conj(),deg=True)**2)),
                bright_count=bright.sum(),bright_kept_pct=100*(bright&(b>=.1*a.max())).sum()/bright.sum(),
                cpu_seconds=elapsed if name=='MaskCNN' else tf if name=='Fusion' else ''))
    lin.csv_write(OUT/'roi.csv',rows);lin.csv_write(OUT/'inventory.csv',inventory)
    keys=['file','numberOfLines','numberOfSamples','step','rangePixelSpacing','azimuthPixelSpacing',
                'rangeSamplingRate','radarFrequency','prf','pass','wavelength']
    info={k:params[k] for k in keys}
    info.update(row_axis='azimuth',col_axis='range',roi_origin='See results/final/origins.csv (one-based)',input_params_sha256=sha256(repo/'数据/slc_params.mat'),
                model=full.provenance(),scipy=scipy.__version__,sva_step=[1,1])
    (OUT/'slc.json').write_text(json.dumps(info,indent=2))

def additional():
    # New stress cases after inspecting the group's 72 examples. No tuning.
    rng=np.random.default_rng(121607)
    rows=[]
    for i in range(36):
        axis=i%2
        strong=(256,256)
        offset=rng.uniform(-.48,.48,2)
        centre=np.array(strong)+offset
        sep=int(rng.choice([7,9,11,13,15]))
        weak=list(strong);weak[axis]+=sep;weak=tuple(weak)
        level=rng.uniform(-30,-15)
        amp=10**(level/20)
        phi=rng.uniform(-np.pi,np.pi)
        x=lin.psf(centre)+lin.psf(weak,amp=amp,phase=phi)
        methods=synthetic(x)
        for row in lin.weak_metrics(x,methods,strong,weak,amp,phi,level,('azimuth','range')[axis],sep):
            rows.append(dict(case=i+1,offset_row=offset[0],offset_col=offset[1],**row))
    lin.csv_write(OUT/'additional36.csv',rows)

if __name__=='__main__':
    test_set();point();roi();print('ROI done',flush=True);weak();additional()
