"""Stripmap RD on a 2048 PRI segment. No reference SLC pixels enter the focuser."""
import sys
from pathlib import Path
from datetime import datetime, timezone
from xml.etree import ElementTree as ET
import numpy as np
from scipy.io import loadmat, savemat
from scipy.fft import fft,ifft,fftfreq
C=299792458.

def seconds(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()

def window(freq,node):
    B=float(node.findtext('processingBandwidth'))
    w=float(node.findtext('windowCoefficient'))
    assert node.findtext('windowType')=='Hamming'
    return (np.abs(freq)<=B/2)*(w+(1-w)*np.cos(2*np.pi*freq/B))

def expj(angle):
    return np.exp(1j*angle).astype('complex64')

def focus(src,xml,out):
    p=loadmat(src,squeeze_me=True)
    z=p.pop('z')
    n,m=z.shape
    assert (n,m)==(2048,8192)
    Fr,prf,fc,dc,Kr,tp,utc,tau,vel=[p[x] for x in ('Fr','PRF','fc','dc','Kr','Tp','utc','tau','vel')]
    root=ET.parse(xml)
    proc=root.find('.//swathProcParams')
    fm=min(root.findall('.//azimuthFmRate'),key=lambda e:abs(seconds(e.findtext('azimuthTime'))-utc))
    poly=np.fromstring(fm.findtext('azimuthFmRatePolynomial'),sep=' ')
    rng=fftfreq(m*2,1/Fr)
    h=expj(np.pi*rng**2/Kr)*window(rng,proc.find('rangeProcessing')).astype('float32')
    # FFT padding around each pulse. Retain 1024 central samples including guards for migration.
    width=1024
    q=np.empty((n,width),'complex64')
    for i in range(0,n,64):
        b=ifft(fft(z[i:i+64],2*m,axis=1)*h,axis=1)
        q[i:i+64]=b[:,m//2-width//2:m//2+width//2]
    raw=np.abs(z[::8,::16])
    del z
    t=tau-tp/2+(np.arange(width)-width//2)/Fr
    R=t*C/2
    fa=fftfreq(n,1/prf)
    dop=(fa-dc+prf/2)%prf-prf/2+dc
    wa=window(dop-dc,proc.find('azimuthProcessing'))
    fm_rate=np.polyval(poly[::-1],t-float(fm.findtext('t0')))
    lam=C/fc
    speed2=-lam*R*fm_rate/2
    D=np.sqrt(1-(lam*dop)**2/(4*speed2[width//2]))
    # Second range compression. Guard samples absorb circular interpolation at both edges.
    u=fft(q,axis=0)
    fr=fftfreq(width,1/Fr)
    inv_k=C*R[width//2]*dop**2/(2*speed2[width//2]*fc**3*D**3)
    u=ifft(fft(u,axis=1)*expj(-np.pi*inv_k[:,None]*fr**2),axis=1)
    v=np.empty((n,512),'complex64')
    cols=np.arange(256,768)
    for i in range(0,n,64):
        src_idx=cols+(1/D[i:i+64,None]-1)*t[cols]*Fr
        taps=np.floor(src_idx).astype(int)[:,:,None]+np.arange(-5,7)
        weights=np.sinc(src_idx[:,:,None]-taps)*np.kaiser(12,4)
        weights/=weights.sum(axis=2,keepdims=True)
        v[i:i+64]=(u[i+np.arange(64)[:,None,None],taps]*weights).sum(axis=2)
    # Use a range-dependent azimuth matched filter; keep the native Doppler frequency axis.
    def az(s2,r,w):
        d=np.sqrt(1-(lam*dop[:,None])**2/(4*s2))
        a=ifft(v*expj((4*np.pi/lam)*r*(d-1))*np.asarray(w,dtype='float32')[:,None],axis=0)
        return a[768:1280].copy()
    result=az(speed2[cols],R[cols],wa)
    bare=az(speed2[cols],R[cols],np.ones(n))
    const=az(vel**2,R[cols]+C*tp/4,wa)
    assert np.isfinite(result).all()
    savemat(out,dict(roi_complex=result,rect_az=bare,constant=const,center_utc=utc,center_tau=tau,
                     Tp=tp,Fr=Fr,PRF=prf,Fdc=dc,raw_preview=raw,compressed_preview=abs(q[::8,::2]),
                     fm_center=fm_rate[width//2],speed=np.sqrt(speed2[width//2]),startPulse=p['startPulse']))
if __name__=='__main__':focus(*sys.argv[1:])
