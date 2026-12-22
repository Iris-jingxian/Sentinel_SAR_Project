"""Start the local Streamlit app; optional path for side-by-side dependencies."""
import os,site,sys
from pathlib import Path
if os.getenv('SAR_EXTRA'):site.addsitedir(os.environ['SAR_EXTRA'])
os.environ['STREAMLIT_GLOBAL_DEVELOPMENT_MODE']='false'
os.environ['STREAMLIT_BROWSER_GATHER_USAGE_STATS']='false'
from streamlit.web.cli import main
root=Path(__file__).resolve().parent
sys.argv=['streamlit','run',str(root/'app.py'),'--server.address=127.0.0.1','--browser.gatherUsageStats=false',
          '--global.developmentMode=false','--server.fileWatcherType=none','--theme.base=light','--theme.backgroundColor=#f5f5f3','--server.port=18653','--theme.primaryColor=#344456',*sys.argv[1:]]
main()
