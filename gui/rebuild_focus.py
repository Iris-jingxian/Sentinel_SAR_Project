"""Rebuild a separate, explicit 3-scene diagnostic. Never overwrite team weights."""
import csv,json,sys,runpy,os
from pathlib import Path
import numpy as np
from scipy.io import loadmat,savemat
import torch

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'python'))
from phase_error import apply_phase_error
from torch.utils.data import Dataset

class Triples(Dataset):
    def __init__(self,manifest,split,split_json,input_domain,range_stride):
        self.root=root
        keep=json.loads(Path(split_json).read_text(encoding='utf8'))[split]
        with Path(manifest).open(encoding='utf8') as f:
            self.rows=[r for r in csv.DictReader(f) if r['scene_id'] in keep]
        if not self.rows: raise ValueError('No scenes for '+split)
        self.stride=range_stride
        self.domain=input_domain

    def __len__(self): return len(self.rows)

    def __getitem__(self,j):
        row=self.rows[j]
        x=loadmat(root/row['input_path'])['input_defocus']
        y=loadmat(root/row['clean_path'])['roi_complex']
        label=loadmat(root/row['label_path'])['alpha'].ravel()
        def channels(z):
            z=z/(abs(z).max()+1e-8)
            return torch.from_numpy(np.stack((z.real,z.imag)).astype('float32'))
        x=x.T[::self.stride]
        if self.domain=='spectral': x=np.fft.fft(x,axis=1)
        return channels(x),channels(y.T[::self.stride]),torch.tensor(label,dtype=torch.float32)

def rebuild():
    folder=root/'data/group_focus'
    folder.mkdir(exist_ok=True,parents=True)
    rows=[]
    for i in (1,2,3):
        clean=f'data/ROIs/ROI_{i}_complex.mat'
        orig=loadmat(root/clean)['roi_complex']
        rng=np.random.default_rng(5160+i)
        for k,alpha in enumerate(np.linspace(.2,1.8,6)):
            for sign in [-1,1]:
                value=float(sign*(alpha+rng.uniform(-.045,.045)))
                label=np.array([value,0,0,0,0,0],np.float32)
                key=f'roi{i}_{k:02}_{sign:+}'
                file=folder/(key+'.mat')
                x=apply_phase_error(orig,label,axis=0)
                savemat(file,dict(input_defocus=x,alpha=label),do_compression=True)
                rel=file.relative_to(root).as_posix()
                rows.append(dict(sample_id=key,scene_id=f'sim_phase_ROI_{i}_complex',
                    input_path=rel,label_path=rel,clean_path=clean,alpha2=label[0],axis=0))
    with (folder/'manifest.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)

if __name__=='__main__':
    import datasets.sar_autofocus_dataset as data
    os.chdir(root)
    torch.manual_seed(731)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    rebuild()
    data.SARAutofocusDataset=Triples
    sys.argv=['train.py','--manifest','data/group_focus/manifest.csv','--epochs','8','--batch-size','3',
              '--spectral','--range-stride','8','--out','weights/group_raf.pth']
    runpy.run_path(str(root/'python/train.py'),run_name='__main__')
