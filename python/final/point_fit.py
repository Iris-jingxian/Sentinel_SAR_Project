"""Local coherent point-response subtraction for isolated oversampled reflectors."""
import numpy as np
from scipy.optimize import least_squares

def point_fit(z,k=4):
    # Used only on oversampled, rectangular-spectrum data. No target labels are inputs.
    if k<2:raise ValueError('Point fitting requires an oversampled sinc PSF.')
    r,c=np.unravel_index(abs(z).argmax(),z.shape)
    rad=6*k
    if min(r,c,z.shape[0]-r-1,z.shape[1]-c-1)<rad:return z.copy(),'edge'
    box=np.s_[r-rad:r+rad+1,c-rad:c+rad+1]
    scale=abs(z[r,c])
    if scale==0:return z.copy(),'empty'
    data=z[box]/scale
    t=np.arange(-rad,rad+1)
    def psf(y,x,ka,kr):
        return np.sinc((t-y)/ka)[:,None]*np.sinc((t-x)/kr)
    def fit(p0,initial):
        def error(p):
            mat=np.stack([psf(*v,*p[-2:]).ravel() for v in p[:-2].reshape(-1,2)],axis=1)
            amp=np.linalg.lstsq(mat,data.ravel(),rcond=None)[0]
            e=data.ravel()-mat@amp
            return np.r_[e.real,e.imag]
        lo=np.r_[p0-1.8,.8*k,.8*k]; hi=np.r_[p0+1.8,1.2*k,1.2*k]
        p=least_squares(error,np.r_[p0,initial],bounds=(lo,hi),max_nfev=24,ftol=1e-10).x
        mat=np.stack([psf(*v,*p[-2:]).ravel() for v in p[:-2].reshape(-1,2)],axis=1)
        amp=np.linalg.lstsq(mat,data.ravel(),rcond=None)[0]
        return p,amp,data-(mat@amp).reshape(data.shape)
    p,amp,e=fit(np.zeros(2),[k,k])
    rms=np.linalg.norm(e)/np.linalg.norm(data)
    if rms>.32:return z.copy(),'unmatched'
    first=np.array(np.unravel_index(abs(e).argmax(),e.shape))-rad
    if abs(e).max()>.015 and max(abs(first))>=k:
        p2,amp2,e2=fit(np.r_[p[:-2],first],p[-2:])
        if np.linalg.norm(e2)<.85*np.linalg.norm(e):
            p,amp,e=p2,amp2,e2
    if np.linalg.norm(e)>.12*np.linalg.norm(data):return z.copy(),'unmatched'
    y=z.copy()
    yy,xx=np.ogrid[-r:z.shape[0]-r,-c:z.shape[1]-c]
    for (dy,dx),value in zip(p[:-2].reshape(-1,2),amp):
        u=(yy-dy)/p[-2]; v=(xx-dx)/p[-1]
        y-=scale*value*(np.sinc(u)*np.sinc(v))*((abs(u)>=1)|(abs(v)>=1))
    return y,'fit'+str(len(amp))
