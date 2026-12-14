"""Run actual Locust clients against a single local uvicorn worker."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd
import requests

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parent
OUT=ROOT/'results'


def main():
    runtime=ROOT/'.runtime';runtime.mkdir(exist_ok=True)
    address='http://127.0.0.1:8010'
    log=(runtime/'server.log').open('w',encoding='utf-8')
    server_env = dict(os.environ, LAB10_LOG_DIR=str(runtime/'load-logs'))
    server=subprocess.Popen([sys.executable,'-m','uvicorn','lab10.src.service:app','--host','127.0.0.1',
                             '--port','8010','--workers','1','--no-access-log'],cwd=REPO,stdout=log,stderr=log,env=server_env)
    rows=[]
    try:
        for _ in range(60):
            if server.poll() is not None:raise RuntimeError('API server exited; inspect .runtime/server.log')
            try:
                if requests.get(address+'/health',timeout=1).status_code==200:break
            except requests.RequestException:pass
            time.sleep(.5)
        else:raise RuntimeError('API startup timed out')
        payload=json.loads((OUT/'example_request.json').read_text())
        for _ in range(10):requests.post(address+'/predict',json=payload,timeout=10).raise_for_status()
        for users in [1,10,50,100]:
            prefix=OUT/f'load_{users}'
            command=[sys.executable,'-m','locust','-f',str(ROOT/'src/locustfile.py'),
                     '--headless','--host',address,'--users',str(users),'--spawn-rate',str(users),
                     '--run-time','20s','--reset-stats','--only-summary','--loglevel','WARNING','--csv',str(prefix)]
            completed=subprocess.run(command,cwd=REPO,capture_output=True,text=True,timeout=90)
            (runtime/f'locust_{users}.log').write_text(completed.stdout+completed.stderr,encoding='utf-8')
            if completed.returncode:raise RuntimeError(f'Locust failed for {users} users; inspect .runtime log')
            stats=pd.read_csv(str(prefix)+'_stats.csv')
            line=stats.loc[stats.Name=='Aggregated'].iloc[0]
            row={'users':users,'requests':int(line['Request Count']),'failures':int(line['Failure Count']),
                 'p50_ms':float(line['50%']),'p95_ms':float(line['95%']),'p99_ms':float(line['99%']),
                 'requests_per_second':float(line['Requests/s']),'duration_setting_seconds':20}
            rows.append(row);pd.DataFrame(rows).to_csv(OUT/'load_summary.csv',index=False)
            print(row,flush=True)
            assert row['requests']>0 and row['failures']==0
        offline=json.loads((REPO/'lab09/results/latency.json').read_text())
        (OUT/'load_protocol.json').write_text(json.dumps({'server':'uvicorn, 1 worker, sync FastAPI endpoint',
            'model':'ONNX FP32, 2 intra-op / 1 inter-op threads','users':[1,10,50,100],
            'warmup':'10 startup forwards + 10 HTTP requests','run_seconds_per_level':20,
            'spawn_rate':'target users per second','stats_reset':'after spawn complete',
            'wait_time_seconds':[.01,.05],'input':'fixed first official Fashion-MNIST test image',
            'client_and_server':'same laptop, loopback HTTP; client competes for CPU',
            'latency_boundary':'Locust HTTP round trip incl. serialization, validation and queueing',
            'offline_lab09':offline,'comparison_limit':'Lab09 main percentiles use PyTorch eager, not ONNX; different runtime and HTTP boundary.',
            'percentiles':'Locust aggregated response-time histograms; rounded, not exact raw-call percentiles'},indent=2),encoding='utf-8')
    finally:
        server.terminate()
        try:server.wait(timeout=10)
        except subprocess.TimeoutExpired:server.kill();server.wait()
        log.close()


if __name__=='__main__':main()
