"""Execute notebook result cells and embed real stdout and PNG output."""
import base64
import contextlib
import io
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]


def main():
    notebook=ROOT/'benchmarking.ipynb'
    data=json.loads(notebook.read_text(encoding='utf-8'))
    namespace={'__name__':'__main__','LAB09_ROOT':ROOT}
    count=0
    for cell in data['cells']:
        if cell['cell_type']!='code':continue
        count+=1;cell['execution_count']=count;cell['outputs']=[]
        def show(*args,**kwargs):
            for number in plt.get_fignums():
                buffer=io.BytesIO();plt.figure(number).savefig(buffer,format='png',dpi=120,bbox_inches='tight')
                cell['outputs'].append({'output_type':'display_data','metadata':{},
                    'data':{'image/png':base64.b64encode(buffer.getvalue()).decode(),'text/plain':'<Figure>'}})
            plt.close('all')
        plt.show=show
        stdout=io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout):exec(compile(''.join(cell['source']),str(notebook),'exec'),namespace)
        except Exception:
            print('Notebook cell failed:',count,file=sys.stderr);raise
        if stdout.getvalue():cell['outputs'].insert(0,{'output_type':'stream','name':'stdout','text':stdout.getvalue()})
    notebook.write_text(json.dumps(data,indent=1),encoding='utf-8')
    print('Executed notebook code cells:',count)


if __name__=='__main__':main()
