"""Reproducible group demo. Every in-memory image uses azimuth rows and range columns."""
from pathlib import Path
import csv,io,os,sys,tempfile,subprocess,json,time,zipfile,hashlib
from functools import lru_cache
import numpy as np
import torch
from scipy.io import loadmat,savemat
from scipy.optimize import minimize_scalar
from PIL import Image

BASE=Path(__file__).resolve().parents[1]
RESULTS=BASE/'results/integration'
for path in ('python','python/guo_sar','python/lin_sidelobe'):
    sys.path.insert(0,str(BASE/path))
import adapter,fusion,run_sidelobe_eval as lin
from model_rafnet import RAFnet
from model_phasegrad import PhaseGradNet
from phase_error import apply_phase_error,apply_phase_compensation,phase_vector
from features import phase_gradient_feature,phase_gradient_slope
torch.set_num_threads(2)

def check(x):
    if x.shape!=(512,512) or not np.iscomplexobj(x) or not np.isfinite(x).all() or abs(x).max()==0:
        raise ValueError('需要非零、有限的 512 × 512 复数矩阵，行方位，列距离。')
    return x.astype(np.complex128)

def engine(*args):
    exe=os.environ.get('SAR_ENGINE_PYTHON',sys.executable)
    proc=subprocess.run([exe,str(BASE/'gui/engine_run.py'),*map(str,args)],cwd=BASE,
                         capture_output=True,encoding='utf-8',errors='replace',timeout=1200)
    if proc.returncode: raise ValueError('MATLAB Engine 调用失败。'+proc.stderr[-600:])

def stage(x,name,k):
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(tmp)/'input.mat'; dst=Path(tmp)/'result.mat'
        savemat(src,{'x':x})
        engine('stage',src,dst,name,k)
        s=loadmat(dst)
        return s['y'],s['alpha'].ravel()

def read_scene(path):
    d=loadmat(path,variable_names=['roi_complex','raw_preview','compressed_preview'])
    if 'roi_complex' not in d: raise ValueError('文件中没有 roi_complex。')
    return check(d['roi_complex']),[d[n] for n in ['raw_preview','compressed_preview'] if n in d]

@lru_cache(maxsize=6)
def network(name):
    f=BASE/'weights'/name
    if not f.exists(): raise FileNotFoundError('缺少权重 '+name)
    if name.startswith('guo'):return adapter.load_cpu_model(f)
    m=PhaseGradNet() if 'phasegrad' in name else RAFnet()
    m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True),strict=True)
    return m.eval()

def entropy(x):
    a=abs(x)
    p=a/(a.sum(axis=0,keepdims=True)+1e-16)
    return float(-(a*np.log2(p+1e-16)).sum()/(a.sum()+1e-16))

def minimum(x):
    # Signed quadratic search. Estimate from high-energy columns, then apply to all columns.
    u=x[:,np.argsort(np.sum(abs(x)**2,axis=0))[-64:]]
    X=np.fft.fft(u,axis=0)
    w=(2*np.pi*np.fft.fftfreq(len(u)))[:,None]**2
    def score(t):return entropy(np.fft.ifft(X*np.exp(-1j*t*w),axis=0))
    grid=np.linspace(-2.5,2.5,41)
    centre=grid[np.argmin([score(t) for t in grid])]
    return minimize_scalar(score,method='bounded',bounds=(centre-.13,centre+.13)).x

@torch.inference_mode()
def refocus(x,method):
    if method=='Off': return x,np.array([0.])
    if method=='MATLAB entropy':return stage(x,'entropy',1)
    if method=='MinEntropy':a=minimum(x)
    elif method=='PhaseGradient':a=phase_gradient_slope(x,0)*len(x)/(8*np.pi**2)
    elif method=='PhaseGradNet':
        f=phase_gradient_feature(x,0)
        a=network('model_phasegrad_best.pth')(torch.tensor(f)[None])[0,0].item()
    elif method in ('RAFnet','RAFnet-new'):
        spec=np.fft.fft(x.T,axis=1)
        z=spec/(abs(spec).max()+1e-8)
        t=torch.from_numpy(np.stack([z.real,z.imag]).astype('float32'))[None]
        a=network('model_best.pth' if method=='RAFnet' else 'group_raf.pth')(t)[0,0].item()
    else:raise ValueError(method)
    return apply_phase_compensation(x,[a],axis=0),np.array([a])

def suppress(x,method,k):
    if method=='Off':return x
    if method=='SVA':return lin.sva2d(x,(k,k))
    if method in ('MATLAB SVA','MATLAB MaskCNN'):return stage(x,'sva' if method.endswith('SVA') else 'cnn',k)[0]
    if method not in ('MaskCNN','NoRSVA','Fusion'): raise ValueError(method)
    model=network('guo_no_rsva.pth' if method=='NoRSVA' else 'guo_mask.pth')
    return (fusion if method=='Fusion' else adapter).predict_complex(model,x,(k,k))

def metrics(name,x,ref,seconds):
    a=abs(x); b=abs(ref); t=b.max()*.1
    p=a/max(a.sum(),1e-15)
    rc=np.unravel_index(b.argmax(),b.shape)
    mask=(b>=t)&(a>0)
    return dict(method=name,amplitude_nrmse=float(np.linalg.norm(a-b)/np.linalg.norm(b)),
        entropy_bits=float(-np.sum(p*np.log2(p+1e-16))),contrast=float(a.std()/max(a.mean(),1e-15)),
        bright_pct=float(100*((b>=t)&(a>=t)).sum()/(b>=t).sum()),
        peak_change_db=float(lin.db20(a[rc]/b.max())),
        phase_rms_deg=float(np.sqrt(np.mean(np.angle(x[mask]*ref[mask].conj(),deg=True)**2))) if mask.any() else None,
        seconds=seconds)

def process(ref,injection,focus,side,k=1):
    ref=check(ref)
    x=apply_phase_error(ref,[injection],axis=0) if injection else ref.copy()
    t=time.perf_counter()
    y,coeff=refocus(x,focus); t1=time.perf_counter()
    z=suppress(y,side,k);t2=time.perf_counter()
    assert np.isfinite(z).all()
    rows=[metrics('input',x,ref,0),metrics('focus/'+focus,y,ref,t1-t),metrics('output/'+side,z,ref,t2-t1)]
    return [x,y,z],rows,coeff

def preview(x,scale):
    a=np.clip((lin.db20(abs(x)/max(scale,1e-12))+45)/45,0,1)
    return Image.fromarray((a*255).astype('uint8'))

def export(ref,zs,rows,coeff,cfg):
    blob=io.BytesIO()
    with zipfile.ZipFile(blob,'w',zipfile.ZIP_DEFLATED) as archive:
        arr=io.BytesIO()
        savemat(arr,dict(reference=ref,input_complex=zs[0],focused=zs[1],output_complex=zs[2],
                          row_axis='azimuth',estimated_alpha=coeff,phase_rad=phase_vector(len(ref),coeff)))
        archive.writestr('images.mat',arr.getvalue())
        for n,z in zip(('input','focus','output'),zs):
            buf=io.BytesIO();preview(z,abs(ref).max()).save(buf,format='PNG')
            archive.writestr(n+'.png',buf.getvalue())
        info=dict(cfg,estimated_alpha=coeff.tolist(),shape=list(ref.shape),row_axis='azimuth',
                  col_axis='range',reference_sha256=hashlib.sha256(ref.tobytes()).hexdigest())
        archive.writestr('parameters.json',json.dumps(info,ensure_ascii=False,indent=2))
        s=io.StringIO()
        w=csv.DictWriter(s,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        archive.writestr('metrics.csv',s.getvalue())
    return blob.getvalue()
