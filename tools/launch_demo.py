"""Launch the local demo; optionally read a credential from a user-specified file."""
import os
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
key_file=os.environ.get('CUSTOMERPULSE_API_KEY_FILE')
if key_file:
    os.environ['GEMINI_API_KEY']=Path(key_file).expanduser().read_text(encoding='utf-8').strip()
os.chdir(root)
os.execv(sys.executable,[sys.executable,'-m','streamlit','run',str(root/'app.py'),
    '--server.address','127.0.0.1','--browser.gatherUsageStats','false',*sys.argv[1:]])
