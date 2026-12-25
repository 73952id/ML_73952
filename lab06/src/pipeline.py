"""Training, MLflow logging, profiling, memory and complete checkpoints."""
import contextlib
import gzip
import json
import os
import random
import threading
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import psutil
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from lab03.src.models import CNN
from .data import prepare_data,seed_worker,WorkerMemoryDataset


class PeakMemory:
    def __init__(self,worker_directory=None):
        self.process = psutil.Process()
        self.event = threading.Event()
        self.peak = 0
        self.worker_directory = worker_directory

    def sample(self):
        while not self.event.is_set():
            total = 0
            try:
                total = self.process.memory_info().rss
            except psutil.Error:
                pass
            if self.worker_directory:
                for file in self.worker_directory.glob('worker_*.json'):
                    try:
                        total += json.loads(file.read_text())['rss']
                    except (OSError,ValueError):
                        pass
            self.peak = max(self.peak,total)
            self.event.wait(.05)

    def start(self):
        self.thread = threading.Thread(target=self.sample,daemon=True)
        self.thread.start()

    def stop(self):
        self.event.set()
        self.thread.join()
        return self.peak


@torch.inference_mode()
def evaluate(model,loader):
    model.eval()
    loss,correct,count = 0.,0,0
    for x,y in loader:
        logits = model(x)
        loss += float(nn.functional.cross_entropy(logits,y,reduction='sum'))
        correct += int((logits.argmax(1)==y).sum())
        count += len(y)
    return loss/count,correct/count


def checkpoint_state(model,optimizer,scheduler,generator,epoch,history,run_id,config):
    return dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict() if scheduler else None,
                epoch=epoch,history=history,mlflow_run_id=run_id,config=config,
                python_rng=random.getstate(),numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(),loader_rng=generator.get_state())


def train_run(root,config):
    if config['device']!='cpu' or config['model']!='lab03_cnn':
        raise ValueError('This measured study uses the prescribed Lab 03 CNN on CPU.')
    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(True)
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
    out = root/config['output']
    out.mkdir(parents=True,exist_ok=True)
    (out/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    train,val,test = prepare_data(root.parent,config.get('train_limit'),config.get('val_limit'),config.get('test_limit'),seed=config['seed'])
    memory_directory = None
    if config['num_workers']:
        memory_directory = out/'worker_memory'
        memory_directory.mkdir(exist_ok=True)
        for file in memory_directory.glob('worker_*.json'):
            file.unlink()
        train = WorkerMemoryDataset(*train.tensors,memory_directory=memory_directory)
    generator = torch.Generator().manual_seed(config['seed'])
    loader = DataLoader(train,batch_size=config['batch_size'],shuffle=True,num_workers=config['num_workers'],
                        generator=generator,worker_init_fn=seed_worker,persistent_workers=False)
    validation = DataLoader(val,batch_size=512,shuffle=False,num_workers=0)
    testing = DataLoader(test,batch_size=512,shuffle=False,num_workers=0)
    # Data preparation uses an independent generator; reset model initialization explicitly.
    torch.manual_seed(config['seed'])
    model = CNN()
    if config['optimizer']=='adam':
        optimizer = torch.optim.Adam(model.parameters(),lr=config['lr'])
    elif config['optimizer']=='sgd':
        optimizer = torch.optim.SGD(model.parameters(),lr=config['lr'],momentum=config['momentum'])
    else:
        raise ValueError(config['optimizer'])
    name = config['scheduler']
    if name=='step':
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer,step_size=config['step_size'],gamma=config['gamma'])
    elif name=='cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['epochs'],eta_min=config['eta_min'])
    elif name=='plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=config['gamma'],patience=config['plateau_patience'])
    elif name=='none':
        scheduler = None
    else:
        raise ValueError(name)
    history,start_epoch,saved = [],1,None
    if config['resume']:
        saved = torch.load(root/config['resume'],map_location='cpu',weights_only=False)
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        if scheduler:
            scheduler.load_state_dict(saved['scheduler'])
        generator.set_state(saved['loader_rng'])
        random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng']); torch.set_rng_state(saved['torch_rng'])
        history,start_epoch = saved['history'],saved['epoch']+1
    tracking = (root/config['tracking_directory']).resolve()
    mlflow.set_tracking_uri(tracking.as_uri())
    mlflow.set_experiment(config['mlflow_experiment'])
    context = mlflow.start_run(run_id=saved['mlflow_run_id']) if saved else mlflow.start_run(run_name=config['run_name'])
    with context as run:
        run_id = run.info.run_id
        if not saved:
            mlflow.log_params({k:str(v) for k,v in config.items() if k not in ['resume','stop_after_epoch']})
            mlflow.log_param('parameters',sum(p.numel() for p in model.parameters()))
            mlflow.set_tags({'dataset':'Fashion-MNIST','precision':'float32','memory':'main RSS sampled every 50ms + worker-reported RSS high-water samples'})
        profile = None
        if config['profile']:
            profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True)
        profiler_context = profile if profile else contextlib.nullcontext()
        for epoch in range(start_epoch,config['epochs']+1):
            if config['stop_after_epoch'] and epoch>config['stop_after_epoch']:
                break
            model.train()
            current_lr = optimizer.param_groups[0]['lr']
            total_loss,count = 0.,0
            wall_stages = dict(data_loading=0.,forward=0.,backward=0.,optimizer_step=0.)
            memory = PeakMemory(memory_directory); memory.start()
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with profiler_context:
                tick = time.perf_counter()
                with torch.profiler.record_function('stage_data_loading'):
                    iterator = iter(loader)
                wall_stages['data_loading'] += time.perf_counter()-tick
                index = 0
                group_size = 0
                while True:
                    tick = time.perf_counter()
                    with torch.profiler.record_function('stage_data_loading'):
                        try:
                            x,y = next(iterator)
                        except StopIteration:
                            break
                    wall_stages['data_loading'] += time.perf_counter()-tick
                    if index % config['accumulation']==0:
                        group_size = min(config['batch_size']*config['accumulation'],len(train)-count)
                    tick = time.perf_counter()
                    with torch.profiler.record_function('stage_forward'):
                        logits = model(x)
                        loss = nn.functional.cross_entropy(logits,y)
                        scaled_loss = loss*(len(y)/group_size)
                    wall_stages['forward'] += time.perf_counter()-tick
                    tick = time.perf_counter()
                    with torch.profiler.record_function('stage_backward'):
                        scaled_loss.backward()
                    wall_stages['backward'] += time.perf_counter()-tick
                    count += len(y)
                    index += 1
                    if index % config['accumulation']==0 or count==len(train):
                        tick = time.perf_counter()
                        with torch.profiler.record_function('stage_optimizer_step'):
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)
                        wall_stages['optimizer_step'] += time.perf_counter()-tick
                    total_loss += float(loss.detach())*len(y)
            train_seconds = time.perf_counter()-started
            peak = memory.stop()
            val_loss,val_accuracy = evaluate(model,validation)
            if scheduler:
                scheduler.step(val_loss) if name=='plateau' else scheduler.step()
            row = dict(epoch=epoch,train_loss=total_loss/count,val_loss=val_loss,val_accuracy=val_accuracy,
                       lr=current_lr,train_seconds=train_seconds,throughput=count/train_seconds,
                       peak_rss_bytes=peak,**{f'{k}_seconds':v for k,v in wall_stages.items()})
            history.append(row)
            pd.DataFrame(history).to_csv(out/'history.csv',index=False)
            mlflow.log_metrics({k:float(v) for k,v in row.items() if k!='epoch'},step=epoch)
            state = checkpoint_state(model,optimizer,scheduler,generator,epoch,history,run_id,config)
            torch.save(state,out/'checkpoint.pt')
            print(f'{config["run_name"]}: epoch {epoch}/{config["epochs"]}, loss={row["train_loss"]:.4f}, val={val_accuracy:.2%}, {train_seconds:.2f}s, {count/train_seconds:.1f} images/s',flush=True)
            if profile:
                events = {event.key:event for event in profile.key_averages()}
                rows = []
                names = ['data_loading','forward','backward','optimizer_step']
                total = sum(events['stage_'+k].cpu_time_total for k in names)
                for key in names:
                    event = events['stage_'+key]
                    rows.append(dict(stage=key,profiler_cpu_ms=event.cpu_time_total/1000,
                                     profiler_share_percent=100*event.cpu_time_total/total,
                                     wall_seconds=wall_stages[key],wall_share_percent=100*wall_stages[key]/sum(wall_stages.values())))
                pd.DataFrame(rows).to_csv(out/'profile_breakdown.csv',index=False)
                trace = out/'profile_trace.json'
                profile.export_chrome_trace(str(trace))
                with trace.open('rb') as src,gzip.open(out/'profile_trace.json.gz','wb') as dest:
                    import shutil
                    shutil.copyfileobj(src,dest)
                trace.unlink()
                profile = None
                profiler_context = contextlib.nullcontext()
        test_loss,test_accuracy = evaluate(model,testing)
        metrics = dict(run_name=config['run_name'],mlflow_run_id=run_id,epochs_completed=history[-1]['epoch'],
                       planned_epochs=config['epochs'],train_rows=len(train),validation_rows=len(val),test_rows=len(test),batch_size=config['batch_size'],num_workers=config['num_workers'],
                       accumulation=config['accumulation'],effective_batch=config['batch_size']*config['accumulation'],
                       optimizer=config['optimizer'],scheduler=config['scheduler'],test_loss=test_loss,test_accuracy=test_accuracy,
                       mean_throughput=float(np.mean([h['throughput'] for h in history])),
                       peak_rss_bytes=max(h['peak_rss_bytes'] for h in history),
                       train_seconds=sum(h['train_seconds'] for h in history),
                       memory_scope='main RSS sampled 50ms + worker self-reported RSS high-water snapshots every 1024 samples; includes runtime/data; shared pages may be counted multiple times',
                       throughput_scope='training loop including iterator startup, excluding validation/checkpoint/MLflow')
        (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
        mlflow.log_metrics({'test_loss':test_loss,'test_accuracy':test_accuracy})
        for artifact in ['config.yaml','history.csv','metrics.json','checkpoint.pt','profile_breakdown.csv','profile_trace.json.gz']:
            if (out/artifact).exists():
                mlflow.log_artifact(str(out/artifact))
        mlflow.set_tag('completed_epochs',metrics['epochs_completed'])
        mlflow.set_tag('interrupted',metrics['epochs_completed']<config['epochs'])
        print(json.dumps(metrics,indent=2),flush=True)
    return metrics
