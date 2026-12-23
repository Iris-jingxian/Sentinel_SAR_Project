"""Independent synthetic profiles. Only validation data are used for model selection."""
from pathlib import Path
import csv, json, platform
import numpy as np
import torch
from SL_adapter import MaskCNN, features

HERE = Path(__file__).resolve().parent
OUT = HERE/'结果'
WEIGHTS = HERE/'权重'

def profiles(n, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(64)[None,:]
    x = np.zeros((n,64),complex)
    y = x.copy()
    count = rng.choice([1,2,4,12,36],n,p=[.25,.32,.18,.15,.1])
    for j in range(36):
        use = count>j
        pos = rng.uniform(5,58,(use.sum(),1))
        if j==0:
            first = pos
        if j==1:
            pos = first[use] + rng.uniform(1.2,5.5,pos.shape)
        d = t-pos
        amp = 1 if j==0 else 10**rng.uniform(-1.65,0,pos.shape)
        p = np.sinc(d)*amp*np.exp(2j*np.pi*rng.random(pos.shape))
        x[use] += p
        y[use] += p*(abs(d)<1)
    # Noise is retained in the reference to discourage indiscriminate attenuation.
    noise = 10**rng.uniform(-5,-.65,(n,1))*(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))
    x += noise
    y += noise
    a, b = abs(x), abs(y)
    return (features(x,1),torch.tensor(a,dtype=torch.float32),torch.tensor(b,dtype=torch.float32))

def loss(model, data):
    f,a,b = data
    e = (model(f)*a-b)[:,4:-4]
    target = b[:,4:-4]
    weight = 1 + 2*(target>.3)
    return ((e**2 + .015*abs(e))*weight).mean()

def train(use, train_set, val_set):
    torch.manual_seed(77)
    model = MaskCNN(use)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.00001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30,eta_min=.0002)
    gen = torch.Generator().manual_seed(177)
    name = 'SL_maskcnn_rsva' if use else 'SL_maskcnn_no_rsva'
    best = float('inf')
    rows=[]
    for epoch in range(1,31):
        model.train()
        batch_loss=[]
        for idx in torch.randperm(len(train_set[0]),generator=gen).split(64):
            batch = tuple(z[idx] for z in train_set)
            opt.zero_grad(set_to_none=True)
            value = loss(model,batch)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            opt.step()
            batch_loss.append(value.item())
        model.eval()
        with torch.no_grad():
            val = loss(model,val_set).item()
        state = dict(epoch=epoch,model=model.state_dict(),use_rsva=use)
        if val<best:
            best=val
            torch.save(state,WEIGHTS/(name+'.pth'))
        if use and epoch in (1,10,20,30):
            torch.save(dict(**state,optimizer=opt.state_dict(),scheduler=schedule.state_dict(),
                            permutation_rng=gen.get_state()),WEIGHTS/f'SL_maskcnn_stage_{epoch:02}.pth')
        rows.append(dict(epoch=epoch,train=np.mean(batch_loss),validation=val,lr=opt.param_groups[0]['lr']))
        schedule.step()
        print(name,epoch,round(val,8),flush=True)
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True,exist_ok=True)
    WEIGHTS.mkdir(parents=True,exist_ok=True)
    meta=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,
              train=[4096,7701],validation=[768,7702],test=[768,7703],device='cpu',epochs=30,
              parameters=sum(p.numel() for p in MaskCNN().parameters()))
    (OUT/'config.json').write_text(json.dumps(meta,indent=2))
    a,b=profiles(*meta['train']),profiles(*meta['validation'])
    for use in [True,False]:
        train(use,a,b)
