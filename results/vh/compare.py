from pathlib import Path
import sys,datetime as dt,json,xml.etree.ElementTree as et
import numpy as np, tifffile
from scipy.io import loadmat,savemat
from scipy.signal import fftconvolve
from scipy.ndimage import uniform_filter
def ncc(a,b):
    return float(np.corrcoef(a.ravel(),b.ravel())[0,1])
def area(tif,y,x,h,w):
    with tifffile.TiffFile(tif) as tf,open(tif,'rb') as f:
        p=tf.pages[0]
        assert p.rowsperstrip==1 and p.sampleformat==5 and p.bitspersample==32 and p.compression==1
        assert y>=0 and x>=0 and y+h<=p.imagelength and x+w<=p.imagewidth
        z=np.empty((h,w),np.complex64)
        for j in range(h):
            f.seek(p.dataoffsets[y+j]+4*x)
            a=np.frombuffer(f.read(4*w),dtype=tf.byteorder+'i2')
            z[j]=a[::2]+1j*a[1::2]
        return z
def find(a,b):
    u=np.abs(a[:240,:]).astype('float64');v=np.abs(b).astype('float64')
    h,w=u.shape
    def sums(z):
        s=np.pad(z.cumsum(0).cumsum(1),((1,0),(1,0)))
        return s[h:,w:]-s[h:,:-w]-s[:-h,w:]+s[:-h,:-w]
    u-=u.mean()
    scores=fftconvolve(v,u[::-1,::-1],mode='valid')/np.sqrt((u*u).sum()*np.maximum(1e-15,sums(v*v)-sums(v)**2/u.size))
    i,j=np.unravel_index(scores[:len(b)-511,:].argmax(),scores[:len(b)-511,:].shape)
    return int(i),int(j),float(scores[i,j])
def compare(rd,tif,xml,dest):
    d=loadmat(rd,squeeze_me=True)
    r=et.parse(xml).find('.//imageInformation')
    first=dt.datetime.fromisoformat(r.findtext('productFirstLineUtcTime')).replace(tzinfo=dt.timezone.utc).timestamp()
    i=round((d['center_utc']-first)/float(r.findtext('azimuthTimeInterval')))-256
    j=round((d['center_tau']-d['Tp']/2-float(r.findtext('slantRangeTime')))*d['Fr'])-256
    print(i,j,{k:d[k] for k in ['center_utc','center_tau','PRF','Fr','Vr','Fdc','Tp']})
    a=d['roi_complex']
    pad=128
    b=area(tif,i-pad,j-pad,512+2*pad,512+2*pad)
    y,x,s=find(a,b)
    ref=b[y:y+512,x:x+512]
    coef=lambda u,v:ncc(np.abs(u),np.abs(v))
    m=dict(half_pulse_samples=d['Tp']*d['Fr']/2,ref_row_1=i+y-pad+1,ref_col_1=j+x-pad+1,row_1=i+1,col_1=j+1,row_shift=y-pad,col_shift=x-pad,fit_ncc=s,unregistered_ncc=coef(a,b[pad:pad+512,pad:pad+512]),check_ncc=coef(a[272:],ref[272:]),ncc=coef(a,ref))
    print(m)
    dest.mkdir(exist_ok=True,parents=True)
    savemat(dest/'slc.mat',{'roi_complex':ref})
    (dest/'metrics.json').write_text(json.dumps(m,indent=2))
if __name__=='__main__':compare(*sys.argv[1:4],Path(sys.argv[4]))
