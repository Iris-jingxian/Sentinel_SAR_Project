"""CPU-only inference adapter. The default TorchScript contract is explicit.
Input/output: float32 [1,2,512,512], channels real,imag, normalized by input
peak amplitude. No separate output normalization or phase reconstruction.
For other model conventions provide an adapter factory function (see README).
Only load trusted local models and adapter code.
"""
from pathlib import Path
import time
import argparse
import importlib.util
import json
import hashlib
import numpy as np
from scipy.io import loadmat, savemat


def load_complex(path, variable):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        d = loadmat(path, variable_names=[variable])
        if variable not in d:
            raise KeyError(f"{variable} not found in {path}")
        a = d[variable]
    except NotImplementedError:
        import hdf5storage
        a = hdf5storage.loadmat(str(path))[variable]
    if a.ndim != 2 or not np.iscomplexobj(a) or not np.isfinite(a).all():
        raise ValueError("Expected finite 2-D complex array; not an amplitude image.")
    return np.asarray(a, dtype=np.complex128)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


class CPUModel:
    def __init__(self, weights, adapter=None, threads=2):
        import torch
        self.torch = torch
        torch.set_num_threads(threads)
        self.weights = Path(weights).resolve()
        if not self.weights.is_file():
            raise FileNotFoundError(f"Trained model unavailable: {self.weights}")
        self.digest = sha256(self.weights)
        self.adapter = None
        if adapter:
            p = Path(adapter).resolve()
            spec = importlib.util.spec_from_file_location("team_sidelobe_adapter", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.model = mod.load_cpu_model(str(self.weights))
            self.adapter = mod.predict_complex
            self.adapter_digest = sha256(p)
        else:
            try:
                self.model = torch.jit.load(str(self.weights), map_location="cpu")
            except Exception as exc:
                raise RuntimeError("Expected trusted TorchScript; for .pth state_dict supply --adapter with architecture and preprocessing.") from exc
            self.adapter_digest = None
        if isinstance(self.model, torch.nn.Module):
            self.model.cpu().eval()

    def predict(self, x):
        if x.shape != (512,512) or not np.iscomplexobj(x) or not np.isfinite(x).all():
            raise ValueError("Expected finite complex 512x512 input. Crop explicitly; do not resize.")
        torch = self.torch
        scale = float(np.max(np.abs(x)))
        if scale <= 0:
            raise ValueError("All-zero input.")
        start = time.perf_counter()
        with torch.inference_mode():
            if self.adapter is not None:
                y = self.adapter(self.model, x.copy())
            else:
                a = np.stack([x.real/scale, x.imag/scale])[None].astype(np.float32)
                out = self.model(torch.from_numpy(a))
                if not isinstance(out, torch.Tensor) or out.shape != (1,2,512,512) or out.is_complex():
                    raise ValueError("Default model must return [1,2,512,512] real/imag. Use adapter for other contracts.")
                out = out.detach().cpu().numpy().astype(np.float64)[0]
                y = scale*(out[0]+1j*out[1])
        elapsed = time.perf_counter()-start
        y = np.asarray(y)
        if y.shape != x.shape or not np.iscomplexobj(y) or not np.isfinite(y).all():
            raise ValueError("Adapter must return finite complex data, same shape and original amplitude units.")
        return y.astype(np.complex128), elapsed

    def provenance(self):
        return {"weights":self.weights.name,"sha256":self.digest,
                "adapter_sha256":self.adapter_digest,"device":"cpu",
                "torch":self.torch.__version__}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--var", default="roi_complex")
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args=ap.parse_args()
    if args.output.resolve() == args.input.resolve():
        ap.error("Output must not overwrite input.")
    x=load_complex(args.input,args.var)
    model=CPUModel(args.weights,args.adapter)
    y, seconds=model.predict(x)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    savemat(args.output,{"network_complex":y,"original_complex":x,"elapsed_s":seconds},do_compression=True)
    info={**model.provenance(),"input_sha256":sha256(args.input),
          "input_variable":args.var,"elapsed_s":seconds,"shape":list(x.shape)}
    args.output.with_suffix(".json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(json.dumps(info,indent=2))

if __name__=="__main__":
    main()
