from pathlib import Path
from scipy.io import savemat
from SL_adapter import load_cpu_model

weights=Path(__file__).resolve().parent/'权重'
model=load_cpu_model(weights/'SL_maskcnn_rsva.pth')
params={}
for n,j in enumerate([0,2,4],1):
    layer=model.net[j]
    params['W'+str(n)]=layer.weight.detach().numpy()[:,:,0].astype('float64')
    params['b'+str(n)]=layer.bias.detach().numpy()[:,None].astype('float64')
savemat(weights/'SL_maskcnn_rsva.mat',params)
