from pathlib import Path
import sys,os,csv
from itertools import product
import numpy as np
from scipy.io import loadmat,savemat
from point_fit import point_fit
b=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(b/'gui'))
import pipeline as p
lin=p.lin
out=b/'results/final'
def cases():
    for axis,sep,level,angle in product(range(2),(6,10,14),(-15,-20,-25,-30),(0,90,180)):
        yield 'fixed',axis,sep,level,np.deg2rad(angle),np.zeros(2),4,0
    for batch,n,seed in [('random',36,121607),('stress',60,204901),('blind',48,102417)]:
        rng=np.random.default_rng(seed)
        for i in range(n):
            shift=rng.uniform(-.48,.48,2)
            sep=int(rng.choice([7,9,11,13,15]))
            level=rng.uniform(-30,-15)
            phi=rng.uniform(-np.pi,np.pi)
            width=rng.uniform(3.8,4.2) if batch=='stress' else (rng.uniform(3.65,4.35) if batch=='blind' else 4)
            yield batch,i%2,sep,level,phi,shift,width,(.003 if batch=='stress' else (.006 if batch=='blind' else 0))

def weak():
    noise=np.random.default_rng(20701)
    rows=[]
    for i,(batch,axis,sep,level,phi,shift,width,std) in enumerate(cases()):
        strong=(256,256);weak=list(strong);weak[axis]+=sep;weak=tuple(weak)
        amp=10**(level/20)
        x=lin.psf(strong+shift,k=(width,width))+lin.psf(weak,k=(width,width),amp=amp,phase=phi)
        if batch=='blind':
            k2=(width,8-width)
            pos=np.array(weak)+noise.uniform(-.4,.4,2)
            x=lin.psf(strong+shift,k=k2)+lin.psf(pos,k=k2,amp=amp,phase=phi)
        if std:x+=std/np.sqrt(2)*(noise.normal(size=x.shape)+1j*noise.normal(size=x.shape))
        fitted,status=point_fit(x)
        if status=='unmatched':fitted=lin.sva2d(x,lin.K)
        methods={'Original':x,'SVA':lin.sva2d(x,lin.K),'MaskCNN':p.suppress(x,'MaskCNN',4),'PointFit':fitted}
        for row in lin.weak_metrics(x,methods,strong,weak,amp,phi,level,('azimuth','range')[axis],sep):
            rows.append(dict(dataset=batch,case=i+1,width=width,noise_rms=std,status=status,**row))
        if (batch,axis,sep,level,phi)==('fixed',1,6,-20,0):
            savemat(out/'pair_test.mat',methods,do_compression=True)
        if (i+1)%24==0:print('Cases',i+1,flush=True)
    lin.csv_write(out/'cases.csv',rows)
    summary=[]
    for batch,method in product(['fixed','random','stress','blind'],methods):
        sub=[r for r in rows if r['dataset']==batch and r['method']==method]
        summary.append(dict(dataset=batch,method=method,n=len(sub),passed=sum(v['detection_and_amp_pass'] for v in sub),
            new_peaks=sum(v['new_off_target_peaks'] for v in sub),detected=sum(v['detected'] for v in sub),
            median_abs_db=np.median([abs(v['weak_center_error_db']) for v in sub])))
    lin.csv_write(out/'summary.csv',summary)
    print(summary,flush=True)
def scene():
    allrows=[]
    for pulse in [19139,10000,28000]:
        pair=loadmat(out/f'pair_{pulse}.mat')
        for key in ['roi_complex','slc']:
            x=p.check(pair[key])
            saved={}
            for method in ['SVA','MaskCNN','NoRSVA','Fusion']:
                y=p.check(p.suppress(x,method,1))
                m=p.metrics(method,y,x,0);del m['seconds']
                allrows.append(dict(pulse=pulse,source=key,**m))
                if method in ['SVA','MaskCNN']:saved[method]=y.astype('complex64')
            savemat(out/f'{pulse}_{key}.mat',saved,do_compression=True)
    lin.csv_write(out/'scenes.csv',allrows)
    x=lin.psf((255.25,256.35),phase=.7)
    methods={'Original':x,'SVA':lin.sva2d(x,lin.K),'MaskCNN':p.suppress(x,'MaskCNN',4),'PointFit':point_fit(x)[0]}
    lin.csv_write(out/'single.csv',lin.metrics(methods,(255,256),[(252,259),(253,260)],48))
    savemat(out/'single_test.mat',methods,do_compression=True)
if __name__=='__main__':scene();weak()
