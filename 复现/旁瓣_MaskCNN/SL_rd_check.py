"""Independent NumPy/SciPy run of the team's broadside range-Doppler simulation."""
from pathlib import Path
import csv
import numpy as np
from scipy.fft import fft,ifft,fftshift,ifftshift,fftfreq
from scipy.io import savemat

OUT=Path(__file__).resolve().parent/'结果'
c=299792458.
fc=5.405e9
lam=c/fc
fr=8.341e7
prf=1612.8
v=7100.
r0=8.5e5
tp=50e-6
bw=40e6
kr=bw/tp
nr,na=2048,1024
dr,da=c/(2*fr),v/prf
ta=(np.arange(na)-na/2)/prf
tr=(np.arange(nr)-nr/2)[:,None]/fr+2*r0/c
targets=np.array([[0,0,1],[-1100,-500,.8],[1080,-520,.9],[-1050,510,.7],[1120,500,.6]])

def image(pts):
    z=np.zeros((nr,na),complex)
    for az,rng,amp in pts:
        R=np.hypot(r0+rng,v*ta-az)
        t=tr-2*R/c
        z+=amp*(abs(t)<=tp/2)*np.exp(1j*np.pi*kr*t*t-4j*np.pi*R/lam)
    # Same even-length range band and centre crop as the group's MATLAB baseline.
    n=2**int(np.ceil(np.log2(nr+np.ceil(tp*fr)-1)))
    pad=(n-nr)//2
    margin=int((fr-bw)/fr*n/2)
    h=np.exp(1j*np.pi*fftfreq(n,1/fr)**2/kr)
    h[n//2-margin:n//2+margin]=0
    for j in range(0,na,64):
        sl=np.s_[:,j:j+64]
        tmp=np.pad(z[sl],((pad,pad),(0,0)))
        z[sl]=ifft(fft(tmp,axis=0)*h[:,None],axis=0)[pad:pad+nr]
    # Secondary range compression; native FFT ordering, zero Doppler centroid.
    fa=fftfreq(na,1/prf)
    D=np.sqrt(1-(lam*fa/(2*v))**2)
    inv_ksrc=c*r0*fa**2/(2*v**2*fc**3*D**3)
    z=fft(ifftshift(z,axes=1),axis=1)
    z=ifft(fft(z,axis=0)*np.exp(-1j*np.pi*fftfreq(nr,1/fr)[:,None]**2*inv_ksrc),axis=0)
    # Range migration correction. Eight samples, circular boundaries.
    rgrid=r0+(np.arange(nr)-nr/2)[:,None]*dr
    for j in range(0,na,64):
        segment=z[:,j:j+64]
        shift=(rgrid/D[j:j+64]-rgrid)/dr
        upper=np.ceil(shift).astype(int)
        result=np.zeros_like(segment)
        norm=np.zeros_like(shift)
        for q in range(-4,4):
            w=np.sinc(upper-shift+q)
            idx=(np.arange(nr)[:,None]+upper+q)%nr
            result+=w*np.take_along_axis(segment,idx,axis=0)
            norm+=w
        segment[:]=result/norm
    # Compress in azimuth using a zero-padded aperture.
    z=fftshift(ifft(z,axis=1),axes=1)
    D=np.sqrt(1-(lam*fftfreq(2*na,1/prf)/(2*v))**2)
    for j in range(0,nr,128):
        block=z[j:j+128]
        padded=np.pad(block,((0,0),(na//2,na//2)))
        filt=np.exp(4j*np.pi*rgrid[j:j+128]*D*fc/c)
        block[:]=ifft(fft(padded,axis=1)*filt,axis=1)[:,na//2:na//2+na]
    return abs(z)/abs(z).max()

def width(p,j):
    t=p[j]/np.sqrt(2)
    l=np.flatnonzero(p[:j]<t)[-1]
    r=np.flatnonzero(p[j+1:]<t)[0]+j+1
    return r-1+(t-p[r-1])/(p[r]-p[r-1])-l-(t-p[l])/(p[l+1]-p[l])

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    records=[]
    for scene,pts in enumerate(([[da/2,dr/2,1]],targets),1):
        a=image(pts)
        assert np.isfinite(a).all()
        for k,(az,rg,s) in enumerate(pts,1):
            r=nr/2+rg/dr
            b=na/2+az/da
            i,j=int(np.floor(r+.5))-16,int(np.floor(b+.5))-16
            u,w=np.unravel_index(a[i:i+33,j:j+33].argmax(),(33,33))
            row,col=i+u,j+w
            wr,wa=width(a[:,col],row),width(a[row],col)
            records.append([scene,k,az,rg,s,r+1,b+1,row+1,col+1,np.hypot(row-r,col-b),a[row,col],wr,wa,wr*dr,wa*da])
            if scene==1:
                d=np.arange(-40,41)
                np.savetxt(OUT/'py_rd_profile.csv',np.c_[d,a[row+d,col],a[row,col+d]],delimiter=',',
                           header='offset,range,azimuth',comments='')
        if scene==2:
            savemat(OUT/'py_rd_overview.mat',dict(overview=a.reshape(nr//2,2,na//2,2).max((1,3)),
                    dA=da,dR=dr,targets=targets),do_compression=True)
    with (OUT/'py_rd_points.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('scene id az_m range_m amplitude expected_row expected_col row col error_px relative_peak range_width_px az_width_px range_width_m az_width_m'.split())
        writer.writerows(records)

if __name__=='__main__':
    main()
