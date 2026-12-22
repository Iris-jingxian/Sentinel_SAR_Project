from pathlib import Path
from scipy.io import savemat
from adapter import load_cpu_model

weights=Path(__file__).resolve().parents[2]/'weights'
model=load_cpu_model(weights/'guo_mask.pth')
params={}
for n,j in enumerate([0,2,4],1):
    layer=model.net[j]
    params['W'+str(n)]=layer.weight.detach().numpy()[:,:,0].astype('float64')
    params['b'+str(n)]=layer.bias.detach().numpy()[:,None].astype('float64')
savemat(weights/'guo_mask.mat',params)
