"""New independent simulation. Compare ungated and noise-regularised fit on identical inputs."""
from side_test import lin,p,point_fit,out
from pathlib import Path
import numpy as np
from scipy.io import savemat
from scipy.ndimage import maximum_filter
def residual_guard(z,k=4):
    fit,status=point_fit(z,k)
    if status in ('unmatched','edge','empty'):
        return lin.sva2d(z,(k,k)),status
    # Outside coherent peaks, shrink the residual according to the complex-noise RMS.
    sigma=np.median(abs(z)[::3,::3])/np.sqrt(np.log(2))
    amplitude=abs(fit)
    local=maximum_filter(amplitude,size=2*k+1)
    weight=np.minimum(1.,np.maximum(0.,(local/max(sigma,1e-12)-4)/3))
    gain=1-(1-weight)*np.minimum(1.,1.5*sigma/np.maximum(amplitude,1.e-12))
    return fit*gain,status

def run():
    rng=np.random.default_rng(650823)
    rows=[]
    for i in range(96):
        axis=i%2
        sep=int(rng.choice([6,8,10,12,14,16]))
        w=rng.uniform(3.65,4.35,2)
        std=rng.uniform(.004,.008)
        origin=np.array([256,256])
        shift=rng.uniform(-.45,.45,(2,2))
        loc=origin.copy();loc[axis]+=sep
        level=rng.uniform(-30,-15);amp=10**(level/20)
        phi=rng.uniform(-np.pi,np.pi)
        x=lin.psf(origin+shift[0],k=w)+lin.psf(loc+shift[1],k=w,amp=amp,phase=phi)
        x+=std/np.sqrt(2)*(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))
        guarded,status=residual_guard(x)
        fitted,_=point_fit(x)
        if status=='unmatched':fitted=lin.sva2d(x,lin.K)
        methods=dict(Original=x,SVA=lin.sva2d(x,lin.K),MaskCNN=p.suppress(x,'MaskCNN',4),PointFit=fitted,Guard=guarded)
        for r in lin.weak_metrics(x,methods,tuple(origin),tuple(loc),amp,phi,level,('azimuth','range')[axis],sep):
            rows.append(dict(case=i+1,status=status,az_width=w[0],rg_width=w[1],noise=std,**r))
        if (i+1)%16==0:print(i+1,flush=True)
    lin.csv_write(out/'noise96.csv',rows)
    summary=[]
    for key in methods:
        part=[r for r in rows if r['method']==key]
        summary.append(dict(method=key,n=len(part),passed=sum(r['detection_and_amp_pass'] for r in part),
            new_peaks=sum(r['new_off_target_peaks'] for r in part),detected=sum(r['detected'] for r in part),
            median_abs_db=np.median([abs(r['weak_center_error_db']) for r in part])))
    lin.csv_write(out/'noise_summary.csv',summary)
    print(summary)
if __name__=='__main__':run()
