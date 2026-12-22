"""Independent checks of the stripmap focuser. All locations in the CSV are one-based."""
from pathlib import Path
import sys,csv
import numpy as np
from scipy.io import loadmat,savemat
from scipy.optimize import minimize
from scipy.fft import fft2,ifft2,fftfreq
from focus import focus,ET,seconds
from window import area,find,ncc

def translate(a,delta):
    y,x=delta
    f=fftfreq(len(a))[:,None]*y+fftfreq(a.shape[1])*x
    return ifft2(fft2(a)*np.exp(-2j*np.pi*f))

def fit(a,r):
    # Only the first 240 rows are used to estimate the fractional offset.
    def loss(v):
        z=translate(a[:240],v)
        return -ncc(abs(z[8:-8,8:-8]),abs(r[8:232,8:-8]))
    return minimize(loss,[0.,0.],method='Powell',bounds=[(-1,1)]*2,tol=1e-5).x

def evaluate(a,b):
    def corr(a,b):return ncc(abs(a),abs(b))
    return dict(full=corr(a,b),top=corr(a[:240],b[:240]),bottom=corr(a[272:],b[272:]),
        complex_corr=float(abs(np.vdot(a,b))/np.linalg.norm(a)/np.linalg.norm(b)))

def check(path,tif,xml,folder,pulse,frozen):
    d=loadmat(path,squeeze_me=True)
    r=ET.parse(xml).find('.//imageInformation')
    i=round((d['center_utc']-seconds(r.findtext('productFirstLineUtcTime')))/float(r.findtext('azimuthTimeInterval')))-256
    j=round((d['center_tau']-d['Tp']/2-float(r.findtext('slantRangeTime')))*d['Fr'])-256
    z=d['roi_complex']
    region=area(tif,i-128,j-128,768,768)
    y,x,_=find(z,region)
    ref=region[y:y+512,x:x+512]
    delta=fit(z,ref)
    shifted=translate(z,delta)
    if frozen is None:frozen=(y,x,delta)
    fy,fx,fd=frozen
    rows=[]
    cases=[('integer',z,ref),('subpixel',shifted,ref),('frozen',translate(z,fd),region[fy:fy+512,fx:fx+512])]
    if 'constant' in d:
        for name in ['constant','rect_az']:
            a=d[name]
            cases.append((name,translate(a,fit(a,ref)),ref))
    for name,a,b in cases:
        dy,dx,dv=(fy,fx,fd) if name=='frozen' else (y,x,delta)
        if name in ('constant','rect_az'):dv=fit(d[name],ref)
        if name=='integer':dv=(0,0)
        rows.append(dict(pulse=pulse,method=name,row=i+dy-127,col=j+dx-127,
                       offset_r=dy-128,offset_c=dx-128,shift_r=dv[0],shift_c=dv[1],**evaluate(a,b)))
    savemat(folder/f'pair_{pulse}.mat',dict(roi_complex=shifted,slc=ref,unshifted=z,delta=delta))
    print(pulse,[(v['method'],round(v['full'],5),round(v['bottom'],5)) for v in rows],y-128,x-128,delta,flush=True)
    return rows,frozen

def run(root,tif,xml,folder):
    folder.mkdir(exist_ok=True,parents=True)
    rows=[]; fixed=None
    for pulse in [19139,10000,28000]:
        path=folder/f'rd_{pulse}.mat'
        focus(root/str(pulse)/'echo.mat',xml,path)
        results,fixed=check(path,tif,xml,folder,pulse,fixed)
        rows.extend(results)
    results,_=check(Path(__file__).resolve().parents[2]/'results/vh/rd.mat',tif,xml,folder,'old',None)
    rows.extend(results[:2])
    with (folder/'registration.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
