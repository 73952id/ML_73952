"""Seven manual sections; all measurements saved, no changes to earlier labs."""
import argparse
import ctypes
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT / '.runtime'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import psutil
import torch
from torch import nn
from torchvision.datasets import FashionMNIST
from lab07.src.models import CNN

OUT = ROOT / 'results'
CHECKPOINT = REPO / 'lab07/results/models/teacher.pt'
ONNX = REPO / 'lab08/results/models/baseline.onnx'
WARMUP, REPETITIONS, ROUNDS = 10, 100, 3


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')


def power():
    class Status(ctypes.Structure):
        _fields_ = [('ac', ctypes.c_ubyte), ('flag', ctypes.c_ubyte),
                    ('percent', ctypes.c_ubyte), ('reserved', ctypes.c_ubyte),
                    ('life', ctypes.c_uint32), ('full', ctypes.c_uint32)]
    state = Status()
    ok = ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(state))
    return {'available': bool(ok), 'ac_connected': state.ac == 1 if ok else None,
            'battery_percent': state.percent if ok else None}


def load_model():
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    model = CNN(checkpoint['channels'], checkpoint['hidden'])
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval()


def images(train=False):
    data = FashionMNIST(str(REPO / 'data'), train=train, download=False)
    x = (data.data.unsqueeze(1).float() / 255 - .2860) / .3530
    return x.contiguous(), data.targets


def session(threads=2):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(ONNX), sess_options=options, providers=['CPUExecutionProvider'])


def measure(fn):
    for _ in range(WARMUP):
        fn()
    values = []
    for _ in range(REPETITIONS):
        tick = time.perf_counter_ns()
        fn()
        values.append((time.perf_counter_ns() - tick) / 1e6)
    return values


def initialize(apps_closed_confirmed=False):
    OUT.mkdir(exist_ok=True)
    assert (ROOT / 'protocol.md').exists()
    config = {'seed': 42, 'warmup': WARMUP, 'repetitions': REPETITIONS, 'rounds': ROUNDS,
              'device': 'cpu', 'dtype': 'float32', 'main_threads': 2, 'interop_threads': 1,
              'batch_sizes': [1,2,4,8,16,32,64,128],
              'thread_counts': sorted(set([1,2,4,8,os.cpu_count()])),
              'matmul_sizes': [128,256,512,1024,2048], 'add_elements': 2**24,
              'protocol_sha256': hashlib.sha256((ROOT/'protocol.md').read_bytes()).hexdigest(),
              'checkpoint_sha256': hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
              'onnx_sha256': hashlib.sha256(ONNX.read_bytes()).hexdigest(),
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save('config.json', config)
    save('conditions.json', {'utc_start': datetime.now(timezone.utc).isoformat(), 'power_start': power(),
          'apps_closed': 'confirmed by user before collection' if apps_closed_confirmed else 'not confirmed', 'python': platform.python_version(),
          'torch': str(torch.__version__), 'onnxruntime': ort.__version__,
          'cpu': platform.processor(), 'logical_cpus': os.cpu_count(),
          'physical_cores': psutil.cpu_count(logical=False), 'platform': platform.platform(),
          'background_load_note': 'Background applications and OS remain active; no affinity or frequency lock.'})
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)


@torch.inference_mode()
def inference():
    x, _ = images()
    x = x[:128]
    model = load_model()
    configurations = [('batch', b, 2) for b in [1,2,4,8,16,32,64,128]]
    configurations += [('threads', 1, t) for t in sorted(set([1,2,4,8,os.cpu_count()]))]
    rows=[]
    for round_id in range(ROUNDS):
        order=list(configurations);random.Random(42+round_id).shuffle(order)
        for kind,batch,threads in order:
            torch.set_num_threads(threads)
            sample=x[:batch].contiguous()
            vals=measure(lambda:model(sample))
            rows.extend({'experiment':kind,'round':round_id,'batch':batch,'threads':threads,
                         'repetition':i,'latency_ms':v} for i,v in enumerate(vals))
            print(kind,round_id,batch,threads,round(float(np.median(vals)),4),'ms',flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'inference_raw.csv',index=False)
    single=frame[(frame.experiment=='batch')&(frame.batch==1)].latency_ms.to_numpy()
    save('latency.json',{f'p{q}_ms':float(np.percentile(single,q)) for q in [50,95,99]})
    fig,ax=plt.subplots();ax.hist(single,bins=30);ax.set(xlabel='Warm latency (ms)',ylabel='Calls',title='Batch-one inference: 3 x 100 calls');fig.tight_layout();fig.savefig(OUT/'latency_histogram.png',dpi=140);plt.close(fig)
    group=frame.groupby(['experiment','batch','threads','round']).latency_ms.median().reset_index(name='median_ms')
    group['samples_per_second']=1000*group.batch/group.median_ms
    group.to_csv(OUT/'round_medians.csv',index=False)
    batches=group[group.experiment=='batch'].groupby('batch').samples_per_second.agg(['median','min','max'])
    batches['adjacent_gain']=batches['median'].pct_change();batches.to_csv(OUT/'throughput.csv')
    fig,ax=plt.subplots();ax.plot(batches.index,batches['median'],'o-');ax.fill_between(batches.index,batches['min'],batches['max'],alpha=.2);ax.set(xscale='log',xlabel='Batch size',ylabel='Samples / second',title='Throughput; shaded range across rounds');ax.set_xticks(batches.index,batches.index);fig.tight_layout();fig.savefig(OUT/'throughput.png',dpi=140);plt.close(fig)
    threads=group[group.experiment=='threads'].groupby('threads').median_ms.agg(['median','min','max'])
    base=threads.loc[1,'median'];threads['speedup']=base/threads['median'];threads.to_csv(OUT/'threads.csv')
    fig,ax=plt.subplots();ax.plot(threads.index,threads.speedup,'o-',label='Measured batch-one speedup');ax.plot(threads.index,threads.index,'--',label='Ideal linear');ax.set(xlabel='CPU threads',ylabel='Speedup relative to 1 thread');ax.legend();fig.tight_layout();fig.savefig(OUT/'thread_speedup.png',dpi=140);plt.close(fig)
    torch.set_num_threads(2)


def cold_start():
    # Each child imports torch afresh; first-forward excludes import and load.
    source="""import time,json,sys
t=time.perf_counter();import torch
sys.path.insert(0,sys.argv[1]);from lab07.src.models import CNN
imports=time.perf_counter()-t;torch.set_num_threads(2);torch.set_num_interop_threads(1)
t=time.perf_counter();c=torch.load(sys.argv[2],map_location='cpu',weights_only=True)
m=CNN(c['channels'],c['hidden']);m.load_state_dict(c['state_dict']);m.eval()
load=time.perf_counter()-t;x=torch.zeros(1,1,28,28)
with torch.inference_mode():
 t=time.perf_counter();m(x);first=time.perf_counter()-t
print(json.dumps(dict(import_ms=imports*1000,load_ms=load*1000,first_forward_ms=first*1000)))
"""
    rows=[]
    for i in range(3):
        result=subprocess.run([sys.executable,'-c',source,str(REPO),str(CHECKPOINT)],capture_output=True,text=True,check=True)
        rows.append(dict(round=i,**json.loads(result.stdout.strip().splitlines()[-1])))
    pd.DataFrame(rows).to_csv(OUT/'cold_start.csv',index=False)


@torch.inference_mode()
def roofline():
    torch.set_num_threads(os.cpu_count())
    rows=[]
    for n in [128,256,512,1024,2048]:
        a=torch.randn(n,n);b=torch.randn(n,n);c=torch.empty_like(a)
        values=measure(lambda:torch.mm(a,b,out=c))
        assert torch.isfinite(c).all()
        seconds=float(np.median(values))/1000
        rows.append(dict(workload='matmul',n=n,median_ms=seconds*1000,flops=2*n**3,
                         min_bytes=12*n*n,intensity=n/6,gflops=2*n**3/seconds/1e9,
                         effective_gb_s=12*n*n/seconds/1e9))
        pd.DataFrame({'n':n,'latency_ms':values}).to_csv(OUT/f'matmul_{n}_raw.csv',index=False)
        print('matmul',n,round(rows[-1]['gflops'],2),'GFLOP/s',flush=True)
    n=2**24;a=torch.randn(n);b=torch.randn(n);c=torch.empty_like(a)
    values=measure(lambda:torch.add(a,b,out=c));assert torch.allclose(c[:100],a[:100]+b[:100])
    seconds=float(np.median(values))/1000
    rows.append(dict(workload='add',n=n,median_ms=seconds*1000,flops=n,min_bytes=12*n,
                     intensity=1/12,gflops=n/seconds/1e9,effective_gb_s=12*n/seconds/1e9))
    pd.DataFrame({'latency_ms':values}).to_csv(OUT/'add_raw.csv',index=False)
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'roofline.csv',index=False)
    compute=max(r['gflops'] for r in rows if r['workload']=='matmul');bandwidth=rows[-1]['effective_gb_s']
    for row in rows:
        row['empirical_balance_flop_per_byte']=compute/bandwidth
        row['classification']='memory-bound candidate' if row['workload']=='add' else ('compute-side / BLAS-overhead candidate' if row['intensity']>=compute/bandwidth else 'memory/cache/overhead candidate')
    pd.DataFrame(rows).to_csv(OUT/'roofline.csv',index=False)
    xx=np.logspace(-2,3,200)
    fig,ax=plt.subplots();ax.loglog(xx,np.minimum(compute,bandwidth*xx),label='Empirical guide (best GEMM + large add)')
    for row in rows:ax.scatter(row['intensity'],row['gflops']);ax.annotate(f"{row['workload']} {row['n']}",(row['intensity'],row['gflops']),fontsize=8)
    ax.set(xlabel='Optimistic arithmetic intensity (FLOP/byte)',ylabel='Achieved GFLOP/s',title='Roofline-style interpretation, not hardware-counter proof');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'roofline.png',dpi=140);plt.close(fig)
    torch.set_num_threads(2)


@torch.inference_mode()
def runtimes():
    torch.set_num_threads(2)
    model=load_model();runtime=session();x,_=images();sample=x[:1].contiguous();array=sample.numpy()
    name=runtime.get_inputs()[0].name
    error=float(np.max(np.abs(model(sample).numpy()-runtime.run(None,{name:array})[0])))
    assert error<1e-4
    funcs={'pytorch':lambda:model(sample),'onnxruntime':lambda:runtime.run(None,{name:array})}
    rows=[]
    for round_id in range(3):
        order=list(funcs);random.Random(420+round_id).shuffle(order)
        for backend in order:
            vals=measure(funcs[backend])
            rows.extend(dict(round=round_id,backend=backend,repetition=i,latency_ms=v) for i,v in enumerate(vals))
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'runtime_raw.csv',index=False)
    med=frame.groupby(['round','backend']).latency_ms.median().unstack()
    med['pytorch_minus_onnx_ms']=med.pytorch-med.onnxruntime;med.to_csv(OUT/'runtime_rounds.csv')
    diff=med.pytorch_minus_onnx_ms
    summary={'max_logit_error':error,'paired_differences_ms':diff.tolist(),
             'paired_difference_range_ms':[float(diff.min()),float(diff.max())],
             'all_rounds_same_direction':bool((diff>0).all() or (diff<0).all()),
             'median_gap_ms':float(diff.median()),
             'within_backend_round_range_ms':{b:float(med[b].max()-med[b].min()) for b in funcs}}
    summary['gap_exceeds_largest_round_range']=abs(summary['median_gap_ms'])>max(summary['within_backend_round_range_ms'].values())
    summary['interpretation']='Three rounds only; local descriptive evidence, no strong significance claim.'
    save('runtime_comparison.json',summary)
    fig,ax=plt.subplots()
    for b in funcs:ax.plot(med.index+1,med[b],'o-',label=b)
    ax.set(xlabel='Round',ylabel='Median batch-one latency (ms)',title='Same protocol; round-to-round variation');ax.legend();fig.tight_layout();fig.savefig(OUT/'runtime_comparison.png',dpi=140);plt.close(fig)


def energy():
    from codecarbon import OfflineEmissionsTracker
    torch.set_num_threads(2)
    x,y=images(train=True)
    ids=torch.randperm(60000,generator=torch.Generator().manual_seed(42))[:55000]
    x,y=x[ids],y[ids]
    torch.manual_seed(42);model=CNN();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    rows=[];training_losses=[]
    for kind in ['training','inference']:
        tracker=OfflineEmissionsTracker(country_iso_code='POL',output_dir=str(OUT),
             output_file=f'codecarbon_{kind}.csv',measure_power_secs=1,tracking_mode='process',
             log_level='error',save_to_file=True)
        calls=0;losses=[]
        if kind=='inference':
            model=load_model();sample=x[:1].contiguous()
            with torch.inference_mode():
                for _ in range(10): model(sample)
        tracker.start();start=time.perf_counter()
        try:
            if kind=='training':
                model.train()
                gen=torch.Generator().manual_seed(42)
                for epoch in range(1):
                    order=torch.randperm(len(x),generator=gen);total=0.
                    for j in range(0,len(x),512):
                        batch=order[j:j+512];optimizer.zero_grad(set_to_none=True)
                        loss=nn.functional.cross_entropy(model(x[batch]),y[batch]);loss.backward();optimizer.step()
                        total+=float(loss.detach())*len(batch);calls+=1
                    losses.append(total/len(x));print('energy training epoch',epoch+1,losses[-1],flush=True)
                training_losses=list(losses)
            else:
                with torch.inference_mode():
                    while time.perf_counter()-start<30:model(sample);calls+=1
        finally:
            tracker.stop()
        data=tracker.final_emissions_data
        if data is None:raise RuntimeError('CodeCarbon returned no estimate')
        rows.append(dict(run=kind,workload='1 full training epoch' if kind=='training' else '30-second warmed batch-one inference',
              calls=calls,measured_wall_seconds=time.perf_counter()-start,**vars(data)))
        save('energy.json',rows)
    save('energy_training_losses.json',{'losses':training_losses,'epochs':1,'train_rows':55000})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['all','inference','cold','roofline','energy','runtimes'],default='all')
    parser.add_argument('--apps-closed',action='store_true',help='Record that the operator confirmed closing unnecessary apps.')
    args=parser.parse_args()
    initialize(apps_closed_confirmed=args.apps_closed)
    if not power()['ac_connected']:
        raise RuntimeError('Connect AC power before the formal benchmark (manual condition).')
    stages={'inference':inference,'cold':cold_start,'roofline':roofline,'energy':energy,'runtimes':runtimes}
    for name,fn in stages.items():
        if args.stage in ['all',name]:print('SECTION',name,flush=True);fn()
    save('power_end.json',power())


if __name__=='__main__':main()
