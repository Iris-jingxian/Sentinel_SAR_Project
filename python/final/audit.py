"""Verify numerical claims independently from the saved arrays. No GPU or MATLAB needed."""
from pathlib import Path
from scipy.io import loadmat
from scipy.fft import fft2,ifft2,fftfreq
import json,hashlib,sys,csv
import numpy as np
from window import area,ncc
base=Path(__file__).resolve().parents[2]
h=base/'results/final'
def read(f):
    return list(csv.DictReader(f.open(encoding='utf-8-sig')))
def write(name,rows):
    with (h/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def audit(data):
    if data is not None:
        for item in json.loads((data/'verification.json').read_text(encoding='utf-8-sig')):
            p=data/item['file']
            assert p.stat().st_size==item['bytes']
            with p.open('rb') as f:
                assert hashlib.file_digest(f,'md5').hexdigest()==item['md5']==item.get('manifest_md5',item['md5'])
        tif=next(data.rglob('s1a*vh*001.tiff'))
        for r in read(h/'origins.csv'):
            z=loadmat(base/f"data/ROIs/ROI_{r['roi']}_complex.mat")['roi_complex']
            assert np.array_equal(z,area(tif,int(r['first_row'])-1,int(r['first_col'])-1,512,512))
        print('VH products and all ROI origins OK')
    reg=read(h/'registration.csv')
    for r in reg:
        if r['method'] not in ('integer','subpixel','frozen'):continue
        d=loadmat(h/('pair_'+r['pulse']+'.mat'))
        ref=d['slc']
        if r['method']=='frozen':
            if data is None:continue
            ref=area(tif,int(r['row'])-1,int(r['col'])-1,512,512)
            freq=fftfreq(512)
            q=ifft2(fft2(d['unshifted'])*np.exp(-2j*np.pi*(float(r['shift_r'])*freq[:,None]+float(r['shift_c'])*freq)))
        else:
            q=d['unshifted' if r['method']=='integer' else 'roi_complex']
            if data is not None:assert np.array_equal(ref,area(tif,int(r['row'])-1,int(r['col'])-1,512,512))
        assert abs(ncc(abs(q),abs(ref))-float(r['full']))<1e-6
        assert abs(ncc(abs(q[272:]),abs(ref[272:]))-float(r['bottom']))<1e-6
    print('Registration OK')
    for file,summary in [('cases','summary'),('noise96','noise_summary')]:
        rows=read(h/(file+'.csv'))
        for r in read(h/(summary+'.csv')):
            group=[e for e in rows if e['method']==r['method'] and e.get('dataset')==r.get('dataset')]
            assert len(group)==int(r['n'])
            assert sum(int(e['detection_and_amp_pass']) for e in group)==int(r['passed'])
            assert sum(int(e['new_off_target_peaks']) for e in group)==int(r['new_peaks'])
    print('Weak targets OK')
    M=loadmat(h/'pair_19139.mat'); B=loadmat(h/'pair_old.mat')
    assert np.array_equal(B['slc'][:-19],M['slc'][19:])
    for v,cut in [(B,slice(0,-19)),(M,slice(19,None))]:
        print('Common 493 lines',*[round(ncc(abs(v[k][cut]),abs(v['slc'][cut])),6) for k in ['unshifted','roi_complex']])
    for pulse in (10000,19139,28000):
        m=loadmat(h/f'matlab_{pulse}.mat')['roi_complex']
        z=loadmat(h/f'rd_{pulse}.mat')['roi_complex']
        assert np.linalg.norm(m-z)/np.linalg.norm(z)<1.e-5
    print('Cross-platform RD OK')

def profiles():
    rows=[]
    for i in (1,2,3):
        d=loadmat(base/f'results/lin_sidelobe/roi{i}_local/sva.mat')
        x=d['original_complex']
        net=loadmat(base/f'results/guo_sar/roi{i}_mask.mat')['network_complex']
        r,c=np.unravel_index(abs(x).argmax(),x.shape)
        for axis in ('range','azimuth'):
            for v in range(512):
                ix=(r,v) if axis=='range' else (v,c)
                values=[20*np.log10(max(abs(z[ix])/abs(x).max(),1.e-12)) for z in (x,d['sva_complex'],net)]
                rows.append(dict(roi=i,axis=axis,row=ix[0]+1,col=ix[1]+1,original_db=values[0],SVA_db=values[1],MaskCNN_db=values[2]))
    write('profiles.csv',rows)
if __name__=='__main__':
    if '--profiles' in sys.argv:profiles()
    data=base/'data/VH'
    if '--data' in sys.argv:data=Path(sys.argv[sys.argv.index('--data')+1])
    if not data.is_dir() and '--quick' not in sys.argv:raise FileNotFoundError(data)
    audit(None if '--quick' in sys.argv else data)
