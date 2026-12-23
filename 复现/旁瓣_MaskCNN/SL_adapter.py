"""Integer-spacing RSVA features and a learned amplitude mask for complex SLC."""
import numpy as np
import torch
from torch import nn

class MaskCNN(nn.Module):
    def __init__(self, use_rsva=True):
        super().__init__()
        self.use_rsva = use_rsva
        self.net = nn.Sequential(nn.Conv1d(28 if use_rsva else 27, 32, 1),
                                 nn.SiLU(), nn.Conv1d(32, 20, 1), nn.SiLU(),
                                 nn.Conv1d(20, 1, 1), nn.Sigmoid())

    def forward(self, f):
        return self.net(f if self.use_rsva else f[:, :27])[:, 0]

def robust_line(x, k):
    """Five taps at integer sampling ratio. I and Q optimized separately."""
    def vertex(a):
        c = a[:, 2*k:-2*k]
        u = a[:, k:-3*k] + a[:, 3*k:-k]
        v = a[:, :-4*k] + a[:, 4*k:]
        lo = hi = c
        for b in (c + .5*u, c + u + .5*v, c + u + v, c + v):
            lo, hi = np.minimum(lo, b), np.maximum(hi, b)
        out = a.copy()
        out[:, 2*k:-2*k] = np.maximum(lo, 0) + np.minimum(hi, 0)
        return out
    return vertex(x.real) + 1j*vertex(x.imag)

def features(x, k):
    # Rotate each neighbourhood to its centre phase and use its local peak as unit.
    a = np.abs(x)
    ph = np.divide(x.conj(), a, out=np.ones_like(x), where=a>0)
    w = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, ((0,0),(4*k,4*k)), mode="reflect"), 8*k+1, axis=1)[:,:,::k]
    scale = np.abs(w).max(axis=-1)
    z = w * (ph/np.where(scale>0, scale, 1))[:,:,None]
    r = np.divide(np.abs(robust_line(x,k)), a, out=np.zeros_like(a), where=a>0)
    f = np.concatenate([z.real,z.imag,np.abs(z),r[:,:,None]],axis=-1)
    return torch.from_numpy(np.ascontiguousarray(f.transpose(0,2,1), dtype=np.float32))

def load_cpu_model(weight_path):
    state = torch.load(weight_path, map_location="cpu", weights_only=True)
    model = MaskCNN(state["use_rsva"])
    model.load_state_dict(state["model"], strict=True)
    return model.eval()

@torch.inference_mode()
def predict_complex(model, x, step=(1,1), block=64):
    """Rows = azimuth. Use (4,4) for the group's synthetic point, (1,1) for ROI."""
    if x.ndim!=2 or not np.iscomplexobj(x) or not np.isfinite(x).all():
        raise ValueError("Expected a finite 2-D complex matrix")
    if len(step)!=2 or any(not isinstance(k,int) or k<1 or n<=8*k for k,n in zip(step,x.shape)) or block<1:
        raise ValueError("Check step, line length and batch size")
    gain = np.ones(x.shape, np.float32)
    for lines, out, k in ((x,gain,step[1]),(x.T,gain.T,step[0])):
        for i in range(0,len(lines),block):
            batch = lines[i:i+block]
            g = model(features(batch,k)).numpy()
            # Keep incomplete neighbourhoods unchanged along this axis.
            g[:,:4*k] = g[:,-4*k:] = 1
            np.minimum(out[i:i+block],g,out=out[i:i+block])
    return x*gain

