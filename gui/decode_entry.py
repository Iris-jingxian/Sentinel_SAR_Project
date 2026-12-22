from pathlib import Path
import os,sys,runpy,site
if os.getenv('SAR_EXTRA'): site.addsitedir(os.environ['SAR_EXTRA'])
folder=Path(__file__).resolve().parents[1]/'python'
sys.path.insert(0,str(folder))
runpy.run_path(str(folder/'decode_s1_raw.py'),run_name='__main__')
