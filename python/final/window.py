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
