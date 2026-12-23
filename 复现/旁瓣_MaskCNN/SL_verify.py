"""Local checks for the release, including the existing team's CPU adapter."""
from pathlib import Path
import csv,json,sys,argparse
import numpy as np
from scipy.io import loadmat
from SL_adapter import robust_line, predict_complex
from SL_fusion import combine

here=Path(__file__).resolve().parent
root=here.parent
args=argparse.ArgumentParser()
args.add_argument('--repo',type=Path,default=root)
repo=args.parse_args().repo
sys.path.insert(0,str(repo/'旁瓣_SVA'))
from SL_cpu_sidelobe_infer import CPUModel,load_complex,sha256
out=here/'结果'
model=CPUModel(here/'权重/SL_maskcnn_rsva.pth',Path(__file__).with_name('SL_adapter.py'))
meta=json.loads((out/'slc.json').read_text())
assert model.digest==meta['model']['sha256']
assert model.adapter_digest==meta['model']['adapter_sha256']
assert np.array_equal(combine(np.array([5.,5.,0.]),np.array([2.,2.,0.]),np.array([1.,0.,0.])),[2,0,0])
rng=np.random.default_rng(574)
x=rng.normal(size=(25,31))+1j*rng.normal(size=(25,31))
for k in (1,2):
    r=robust_line(x,k)
    for i in range(x.shape[0]):
        for j in range(2*k,x.shape[1]-2*k):
            cand=[x[i,j]+u*(x[i,j-k]+x[i,j+k])+v*(x[i,j-2*k]+x[i,j+2*k])
                  for u,v in ((0,0),(.5,0),(1,.5),(1,1),(0,1))]
            def closest(a):
                return np.clip(0,min(a),max(a))
            assert abs(r[i,j]-complex(closest(np.real(cand)),closest(np.imag(cand))))<1e-12
y=predict_complex(model.model,x)
assert np.max(abs(y))>0
assert np.all(abs(y)<=abs(x)+1e-10)
assert np.max(abs(predict_complex(model.model,3*x)-3*y))<1e-5
assert np.max(abs(predict_complex(model.model,x.T).T-y))<1e-5
assert not predict_complex(model.model,x*0).any()
for bad in (x.real,x[:2],x*np.nan):
    try: predict_complex(model.model,bad)
    except ValueError: continue
    raise AssertionError("Invalid input accepted")
for row in csv.DictReader((out/'inventory.csv').open(encoding='utf-8-sig')):
    p=repo/'数据'/'旁瓣_ROI'/row['file']
    assert sha256(p)==row['sha256']
    x=load_complex(p,'roi_complex')
    stored=loadmat(out/('roi'+row['roi']+'_mask.mat'))
    assert np.array_equal(stored['original_complex'],x)
    y,_=model.predict(x)
    assert np.max(abs(stored['network_complex']-y))<1e-5*np.max(abs(x))
    assert np.max(abs(np.imag(y*np.conj(x)))) < 1e-10*np.max(abs(x))**2
    assert np.all(abs(y)<=abs(x)+1e-9)
    print('ROI',row['roi'],'OK')
print('Model, RSVA, input, amplitude, axes and MAT reload checks passed.')
