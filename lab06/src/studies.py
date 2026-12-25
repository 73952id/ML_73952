"""Run each study in its own process, including Windows loader workers."""
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from lab03.src.models import CNN


class Studies:
    def __init__(self,root):
        self.root = Path(root).resolve()
        self.out = self.root/'results'
        (self.out/'configs').mkdir(parents=True,exist_ok=True)
        self.base = yaml.safe_load((self.root/'config.yaml').read_text())

    def run(self,name,**changes):
        config = copy.deepcopy(self.base)
        config.update(changes)
        config.update(run_name=name,output=f'results/runs/{name}')
        path = self.out/'configs'/f'{name}.yaml'
        path.write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
        folder = self.root/config['output']
        metrics = folder/'metrics.json'
        target = config['stop_after_epoch'] or config['epochs']
        if metrics.exists() and json.loads(metrics.read_text())['epochs_completed']==target:
            saved = yaml.safe_load((folder/'config.yaml').read_text())
            if saved==config:
                print(f'Using completed run {name}.',flush=True)
                return json.loads(metrics.read_text())
        subprocess.run([sys.executable,str(self.root/'src'/'train.py'),'--config',str(path)],
                       cwd=self.root.parent,check=True)
        return json.loads(metrics.read_text())

    def baseline(self):
        return self.run('baseline')

    def profile(self):
        result = self.run('profile',epochs=1,profile=True)
        data = pd.read_csv(self.out/'runs'/'profile'/'profile_breakdown.csv')
        data.to_csv(self.out/'profile_breakdown.csv',index=False)
        fig,ax = plt.subplots(figsize=(8,4))
        ax.bar(data.stage,data.profiler_share_percent)
        ax.set(ylabel='Share of four profiled scopes (%)',title='torch.profiler: one full training epoch')
        fig.tight_layout(); fig.savefig(self.out/'profile_breakdown.png',dpi=160); plt.close(fig)
        return data

    def workers(self):
        rows = []
        for workers in [0,1,2,4,8]:
            result = self.run(f'workers_{workers}',epochs=1,num_workers=workers)
            history = pd.read_csv(self.out/'runs'/f'workers_{workers}'/'history.csv')
            row = dict(result,data_loading_seconds=float(history.data_loading_seconds.iloc[0]),
                       data_loading_share=100*float(history.data_loading_seconds.iloc[0])/float(history.train_seconds.iloc[0]))
            rows.append(row)
            pd.DataFrame(rows).to_csv(self.out/'workers.csv',index=False)
        data = pd.DataFrame(rows)
        fig,axes = plt.subplots(1,2,figsize=(10,4))
        axes[0].plot(data.num_workers,data.mean_throughput,'o-')
        axes[0].set(xlabel='num_workers',ylabel='Training images/s')
        axes[1].plot(data.num_workers,data.peak_rss_bytes/2**20,'o-')
        axes[1].set(xlabel='num_workers',ylabel='Peak process-tree RSS (MiB)')
        for ax in axes:
            ax.set_xticks([0,1,2,4,8]); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(self.out/'workers.png',dpi=160); plt.close(fig)
        return data

    def batches(self):
        rows = []
        for batch in [32,64,128,256,512]:
            # The baseline is exactly the batch-128 Adam/no-scheduler run.
            name = 'baseline' if batch==128 else f'batch_{batch}'
            rows.append(self.run(name,batch_size=batch,epochs=5))
            pd.DataFrame(rows).to_csv(self.out/'batch_sizes.csv',index=False)
        data = pd.DataFrame(rows)
        fig,axes = plt.subplots(1,3,figsize=(12,4))
        for ax,column,label,scale in zip(axes,['mean_throughput','peak_rss_bytes','test_accuracy'],
                                       ['Training images/s','Peak RSS (MiB)','Test accuracy (%)'],[1,1/2**20,100]):
            ax.plot(data.batch_size,data[column]*scale,'o-')
            ax.set(xlabel='Batch size',ylabel=label); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(self.out/'batch_sizes.png',dpi=160); plt.close(fig)
        return data

    def schedules(self):
        rows = []
        fig,axes = plt.subplots(1,2,figsize=(11,4))
        for ax,optimizer in zip(axes,['sgd','adam']):
            for scheduler in ['step','cosine','plateau']:
                name = f'{optimizer}_{scheduler}'
                lr = .05 if optimizer=='sgd' else .001
                rows.append(self.run(name,optimizer=optimizer,scheduler=scheduler,lr=lr,epochs=10))
                pd.DataFrame(rows).to_csv(self.out/'optimizers_schedulers.csv',index=False)
                history = pd.read_csv(self.out/'runs'/name/'history.csv')
                ax.plot(history.epoch,100*history.val_accuracy,'o-',label=scheduler)
            ax.set(xlabel='Epoch',ylabel='Validation accuracy (%)',title=optimizer)
            ax.legend(); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(self.out/'schedulers.png',dpi=160); plt.close(fig)
        return pd.DataFrame(rows)

    def accumulation(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        a = CNN(); b = copy.deepcopy(a)
        errors = []
        # Include a short final group, which must not be divided blindly by four.
        for group in [256,216]:
            a.zero_grad(); b.zero_grad()
            x = torch.randn(group,1,28,28); y = torch.randint(10,(group,))
            torch.nn.functional.cross_entropy(a(x),y).backward()
            for start in range(0,group,64):
                end = min(start+64,group)
                loss = torch.nn.functional.cross_entropy(b(x[start:end]),y[start:end])
                (loss*(end-start)/group).backward()
            error = max(float((pa.grad-pb.grad).abs().max()) for pa,pb in zip(a.parameters(),b.parameters()))
            errors.append(dict(group_size=group,max_absolute_gradient_error=error))
            assert error<1e-5,error
        pd.DataFrame(errors).to_csv(self.out/'accumulation_gradient_check.csv',index=False)
        direct = self.run('accum_direct',batch_size=256,accumulation=1,epochs=3,optimizer='sgd',lr=.05)
        accumulated = self.run('accum_micro',batch_size=64,accumulation=4,epochs=3,optimizer='sgd',lr=.05)
        ha = pd.read_csv(self.out/'runs'/'accum_direct'/'history.csv')
        hb = pd.read_csv(self.out/'runs'/'accum_micro'/'history.csv')
        metrics = dict(test_accuracy_difference=abs(direct['test_accuracy']-accumulated['test_accuracy']),
                       max_train_loss_difference=float((ha.train_loss-hb.train_loss).abs().max()),
                       max_val_accuracy_difference=float((ha.val_accuracy-hb.val_accuracy).abs().max()))
        assert metrics['max_train_loss_difference']<.02
        assert metrics['max_val_accuracy_difference']<.01
        (self.out/'accumulation_check.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
        pd.DataFrame([direct,accumulated]).to_csv(self.out/'accumulation.csv',index=False)
        fig,axes = plt.subplots(1,2,figsize=(10,4))
        for history,label in [(ha,'batch 256'),(hb,'batch 64 x 4')]:
            axes[0].plot(history.epoch,history.train_loss,'o-',label=label)
            axes[1].plot(history.epoch,100*history.val_accuracy,'o-',label=label)
        axes[0].set(xlabel='Epoch',ylabel='Training CE'); axes[1].set(xlabel='Epoch',ylabel='Validation accuracy (%)')
        for ax in axes:
            ax.legend(); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(self.out/'accumulation.png',dpi=160); plt.close(fig)
        return metrics

    def resume(self):
        reference = self.run('resume_reference',epochs=5,scheduler='step',step_size=2)
        folder = self.out/'runs'/'resume_interrupted'
        final = folder/'metrics.json'
        if not final.exists() or json.loads(final.read_text())['epochs_completed']!=5:
            self.run('resume_interrupted',epochs=5,scheduler='step',step_size=2,stop_after_epoch=3)
            shutil.copy2(folder/'checkpoint.pt',folder/'epoch3_checkpoint.pt')
            shutil.copy2(folder/'metrics.json',folder/'interrupted_metrics.json')
            config = copy.deepcopy(self.base)
            config.update(run_name='resume_interrupted',output='results/runs/resume_interrupted',
                          epochs=5,scheduler='step',step_size=2,resume='results/runs/resume_interrupted/epoch3_checkpoint.pt')
            path = self.out/'configs'/'resume_from_epoch3.yaml'
            path.write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
            subprocess.run([sys.executable,str(self.root/'src'/'train.py'),'--config',str(path)],cwd=self.root.parent,check=True)
        a = torch.load(self.out/'runs'/'resume_reference'/'checkpoint.pt',map_location='cpu',weights_only=False)
        b = torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False)
        error = max(float((a['model'][key]-b['model'][key]).abs().max()) for key in a['model'])
        ha = pd.DataFrame(a['history']); hb = pd.DataFrame(b['history'])
        curve_error = float(np.max(np.abs(ha[['train_loss','val_loss','val_accuracy','lr']].to_numpy()-hb[['train_loss','val_loss','val_accuracy','lr']].to_numpy())))
        assert error<1e-7 and curve_error<1e-10,(error,curve_error)
        result = dict(interrupted_after_epoch=3,resumed_in_new_process=True,final_epoch=b['epoch'],
                      max_parameter_error=error,max_curve_error=curve_error,
                      same_mlflow_run_id=b['mlflow_run_id']==torch.load(folder/'epoch3_checkpoint.pt',map_location='cpu',weights_only=False)['mlflow_run_id'])
        (self.out/'resume_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        fig,ax = plt.subplots(figsize=(7,4))
        ax.plot(ha.epoch,ha.val_loss,'o-',label='Uninterrupted')
        ax.plot(hb.epoch,hb.val_loss,'x--',label='Interrupted + resumed')
        ax.axvline(3.5,color='gray',linestyle=':',label='Process restarted')
        ax.set(xlabel='Epoch',ylabel='Validation loss'); ax.legend(); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(self.out/'resume.png',dpi=160); plt.close(fig)
        return result
