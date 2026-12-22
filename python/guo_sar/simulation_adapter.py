"""Adapter for lin_sidelobe/run_sidelobe_eval.py simulation only, k=4."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import adapter

load_cpu_model=adapter.load_cpu_model

def predict_complex(model,x):
    return adapter.predict_complex(model,x,step=(4,4))
