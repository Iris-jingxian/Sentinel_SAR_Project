"""Locate legacy ROI using exact sample sequences, then compare every complex value."""
from pathlib import Path
import numpy as np
import tifffile, sys, csv
from scipy.io import loadmat
base=Path(__file__).resolve().parents[2]
with tifffile.TiffFile(sys.argv[1]) as f:
    p=f.pages[0]
    assert p.rowsperstrip==1 and p.sampleformat==5 and p.compression==1
    rows,cols=p.shape
    assert np.all(np.diff(p.dataoffsets)==4*cols)
    offset=p.dataoffsets[0]
    dtype=f.byteorder+'i2'
samples={}
for i in [1,2,3]:
    x=loadmat(base/f'data/ROIs/ROI_{i}_complex.mat')['roi_complex']
    samples[i]=np.stack((x.real,x.imag),axis=-1).astype(dtype)
found=[]
with open(sys.argv[1],'rb') as f:
    f.seek(offset)
    for row in range(0,rows,256):
        block=f.read(256*cols*4)
        for i,u in list(samples.items()):
            k=block.find(u[0,:24].tobytes())
            if k<0: continue
            dr,c=divmod(k//4,cols)
            r=row+dr
            mem=np.memmap(sys.argv[1],dtype=dtype,mode='r',shape=(rows,cols,2),offset=offset)
            actual=mem[r:r+512,c:c+512].copy()
            del mem
            orig=loadmat(base/f'data/ROIs/ROI_{i}_complex.mat')['roi_complex']
            assert np.array_equal(actual[:,:,0]+1j*actual[:,:,1],orig)
            found.append([i,r+1,c+1,r+512,c+512,orig.size,0])
            print(found[-1],flush=True)
            del samples[i]
        if not samples:break
with (base/'results/final/origins.csv').open('w',newline='') as out:
    w=csv.writer(out)
    w.writerow(['roi','first_row','first_col','last_row','last_col','complex_samples','max_error'])
    w.writerows(sorted(found))
assert not samples,list(samples)
