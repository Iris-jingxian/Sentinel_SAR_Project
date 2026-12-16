"""MATLAB Engine worker. May run with a different Python interpreter from Streamlit."""
import sys
from pathlib import Path
import matlab.engine

base=Path(__file__).resolve().parents[1]
e=matlab.engine.start_matlab('-nodesktop -nosplash' if sys.argv[1]=='raw' else '-nodesktop -nosplash -nojvm')
try:
    e.cd(str(base),nargout=0)
    for sub in ('','utils','lin_sidelobe','guo_sar','integration'):
        e.addpath(str(base/'matlab'/sub),nargout=0)
    job,*args=sys.argv[1:]
    if job=='demo':
        e.group_rd(*args,nargout=0)
    elif job=='raw':
        dat,xml,py,dest=args
        folder=Path(dest).parent
        e.vh_prepare(dat,xml,py,str(folder),19139.,nargout=0)
        e.vh_focus(str(folder/'echo.mat'),xml,dest,nargout=0)
    elif job=='stage':
        e.group_stage(*args[:-1],float(args[-1]),nargout=0)
    elif job=='verify':
        p=base/'results/integration'
        print('READY',flush=True)
        e.guo_rd_check(nargout=0)
        e.guo_compare(nargout=0)
        e.group_rd(str(p/'rd_demo.mat'),nargout=0)
        for f in ('group_read_raw','group_delay','group_raw','group_rd','group_entropy','group_stage'):
            e.eval("assert(nargin('"+f+"')~=0)",nargout=0)
        for mode in ('sva','cnn','entropy'):
            e.group_stage(str(p/'stage_input.mat'),str(p/(mode+'.mat')),mode,1.,nargout=0)
        print('ENGINE OK',e.version())
    else:
        raise ValueError('Unknown operation')
finally:
    e.quit()
