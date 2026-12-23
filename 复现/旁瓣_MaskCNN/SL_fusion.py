"""Optional amplitude selector with the 0.8 threshold from CN110333489A [0264]."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import SL_adapter

load_cpu_model=SL_adapter.load_cpu_model

def combine(x, cnn, rsva):
    a=np.abs(x)
    r=np.abs(rsva)
    ratio=np.divide(r,a,out=np.zeros_like(r),where=a>0)
    return np.where(abs(r-a)>.8*a, x*ratio, cnn)

def predict_complex(model,x,step=(1,1)):
    cnn=SL_adapter.predict_complex(model,x,step)
    r=SL_adapter.robust_line(SL_adapter.robust_line(x,step[1]).T,step[0]).T
    return combine(x,cnn,r)
