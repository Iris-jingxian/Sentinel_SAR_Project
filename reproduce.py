"""Run from the project root in a working copy. MATLAB batch is needed for --imaging."""
import os,sys,subprocess,argparse,shutil
from pathlib import Path
base=Path(__file__).resolve().parent
os.chdir(base)
data=base/'data/VH'
out=base/'results/final'
py=sys.executable
os.environ.update(MPLBACKEND='Agg',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
def run(*args):
    print('Running',*args,flush=True)
    subprocess.run(list(map(str,args)),check=True)
def python(name,*args):run(py,'-B',name,*args)
def batch(cmd):
    exe=os.environ.get('SAR_MATLAB') or shutil.which('matlab')
    if not exe:raise RuntimeError('Set SAR_MATLAB to the full path of matlab.exe')
    run(exe,'-batch',"addpath('matlab','matlab/utils','matlab/guo_sar','matlab/integration');"+cmd)
def q(p):return "'"+str(p).replace("'","''")+"'"
def single(pattern):
    found=list(data.rglob(pattern))
    if len(found)!=1:raise RuntimeError(f'One VH input expected for {pattern}')
    return found[0]
ap=argparse.ArgumentParser()
for op in ['imaging','train','side','cross','all','quick']:ap.add_argument('--'+op,action='store_true')
args=ap.parse_args()
has_raw=(data/'verification.json').is_file()
if (args.imaging or args.all) and not has_raw:
    ap.error('Restore data/VH from the full experiment archive before rebuilding Level-0 images.')
if not has_raw and not args.quick:
    print('No data/VH found. Checking stored arrays only. Raw hashes and TIFF origin checks skipped.',flush=True)
if args.imaging or args.all:
    raw,xml,tif=map(single,['*072e7e.dat','s1a*001.xml','s1a*001.tiff'])
    temp=base/'work/strips'
    temp.mkdir(exist_ok=True,parents=True)
    python('python/final/locate.py',tif)
    batch("guo_rd_check; for j=[19139,10000,28000], vh_prepare("+q(raw)+","+q(xml)+","+q(py)+",fullfile("+q(temp)+",num2str(j)),j);end")
    python('python/final/validate.py',temp,tif,xml,out)
    batch("compare_vh("+q(temp)+","+q(xml)+","+q(out)+")")
    python('python/guo_sar/rd_check.py')
if args.train or args.all:
    python('python/guo_sar/train.py')
    python('python/guo_sar/export_mat.py')
if args.side or args.train or args.all:
    for script in ['evaluate','summarize','verify']:python('python/guo_sar/'+script+'.py')
    for script in ['side_test','noise_check']:python('python/final/'+script+'.py')
if args.cross or args.all:batch('final_check')
if any([args.side,args.imaging,args.train,args.cross,args.all]):
    python('python/final/gallery.py')
    verify_args=['--data',data] if has_raw and not args.quick else ['--quick']
    python('python/final/audit.py','--profiles',*verify_args)
elif args.quick or not has_raw:python('python/final/audit.py','--quick')
else:python('python/final/audit.py','--data',data)
print('Verification passed.')
