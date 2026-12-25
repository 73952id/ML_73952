"""Lab 11: corruption, FGSM defence and Adult group evaluation."""
import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torchvision.datasets import FashionMNIST

from lab07.src.models import CNN

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'lab11/results'


class RawModel(torch.nn.Module):
    def __init__(self, network):
        super().__init__(); self.network = network

    def forward(self, x):
        return self.network((x - .2860) / .3530)


def fgsm(model, x, y, epsilon):
    if epsilon == 0:
        return x.detach()
    z = x.detach().requires_grad_(True)
    loss = torch.nn.functional.cross_entropy(model(z), y)
    gradient, = torch.autograd.grad(loss, z)
    return (z + epsilon * gradient.sign()).clamp(0, 1).detach()


def accuracy(model, x, y, epsilon=0):
    model.eval(); correct = 0
    for start in range(0, len(x), 128):
        batch, labels = x[start:start+128], y[start:start+128]
        batch = fgsm(model, batch, labels, epsilon)
        with torch.no_grad():
            correct += int((model(batch).argmax(1) == labels).sum())
    return correct / len(x)


def images():
    torch.manual_seed(42); torch.set_num_threads(2)
    raw = FashionMNIST(str(ROOT/'data'), train=True, download=False)
    test = FashionMNIST(str(ROOT/'data'), train=False, download=False)
    network = CNN(); saved = torch.load(ROOT/'lab07/results/models/teacher.pt', map_location='cpu', weights_only=True)
    network.load_state_dict(saved['state_dict'] if 'state_dict' in saved else saved)
    model = RawModel(network).eval()
    x = test.data.unsqueeze(1).float()/255; y = test.targets
    rows = []
    for kind, levels in [('noise', [0,.05,.1,.2]), ('blur',[0,1,2]), ('brightness',[.5,.75,1,1.25,1.5])]:
        for level in levels:
            if kind == 'noise':
                generator = torch.Generator().manual_seed(42)
                corrupted = (x + level*torch.randn(x.shape, generator=generator)).clamp(0,1)
            elif kind == 'blur':
                corrupted = torch.from_numpy(gaussian_filter(x.numpy(), sigma=(0,0,level,level))) if level else x
            else:
                corrupted = (x*level).clamp(0,1)
            row = dict(corruption=kind, severity=level, accuracy=accuracy(model,corrupted,y))
            rows.append(row); print(row, flush=True)
    pd.DataFrame(rows).to_csv(OUT/'corruptions.csv',index=False)
    fig, axes = plt.subplots(1,3,figsize=(12,3))
    for ax,kind in zip(axes,['noise','blur','brightness']):
        frame=pd.DataFrame(rows).query('corruption == @kind')
        ax.plot(frame.severity,frame.accuracy,'o-');ax.set(title=kind,xlabel='severity',ylabel='accuracy')
    fig.tight_layout();fig.savefig(OUT/'robustness.png');plt.close(fig)
    epsilons=[0,.01,.02,.05,.1]
    attack=[dict(model='baseline',epsilon=e,accuracy=accuracy(model,x,y,e)) for e in epsilons]
    # Fine-tune only the same 55,000 official training IDs used by the teacher.
    ids=torch.randperm(60000,generator=torch.Generator().manual_seed(42))[:55000]
    defended=copy.deepcopy(model);optimizer=torch.optim.Adam(defended.parameters(),lr=.0001)
    history=[]
    for epoch in range(2):
        order=ids[torch.randperm(len(ids))];total=0.
        for indices in order.split(128):
            batch=raw.data[indices].unsqueeze(1).float()/255;labels=raw.targets[indices]
            defended.eval(); adversarial=fgsm(defended,batch,labels,.03)
            defended.train();optimizer.zero_grad(set_to_none=True)
            clean_loss=torch.nn.functional.cross_entropy(defended(batch),labels)
            robust_loss=torch.nn.functional.cross_entropy(defended(adversarial),labels)
            loss=.5*clean_loss+.5*robust_loss;loss.backward();optimizer.step()
            total+=float(loss.detach())*len(indices)
        history.append(dict(epoch=epoch+1,loss=total/len(ids)));print(history[-1],flush=True)
    defended.eval();torch.save(defended.network.state_dict(),OUT/'defended.pt')
    attack += [dict(model='defended',epsilon=e,accuracy=accuracy(defended,x,y,e)) for e in epsilons]
    frame=pd.DataFrame(attack);frame.to_csv(OUT/'fgsm.csv',index=False)
    pd.DataFrame(history).to_csv(OUT/'defence_history.csv',index=False)
    for name,g in frame.groupby('model'):plt.plot(g.epsilon,g.accuracy,'o-',label=name)
    plt.xlabel('FGSM epsilon');plt.ylabel('accuracy');plt.legend();plt.tight_layout();plt.savefig(OUT/'fgsm.png');plt.close()


def group_metrics(y, pred, sensitive, variant):
    rows=[]
    for attribute in ['sex','race']:
        for group in sorted(sensitive[attribute].unique()):
            mask=(sensitive[attribute].to_numpy()==group);a=y[mask];b=pred[mask]
            rows.append(dict(variant=variant,attribute=attribute,group=group,n=int(mask.sum()),
                             accuracy=float((a==b).mean()),positive_rate=float(b.mean()),
                             TPR=float(b[a==1].mean()) if (a==1).any() else np.nan,
                             FPR=float(b[a==0].mean()) if (a==0).any() else np.nan))
    return rows


def fairness():
    ds=fetch_openml(name='adult',version=2,as_frame=True,data_home=str(ROOT/'data/openml'))
    data=ds.data.copy();y=np.asarray(ds.target.astype(str).str.contains('>50K'),dtype=int)
    sensitive=data[['sex','race']].astype(str);data=data.drop(columns=['sex','race'])
    train,test=train_test_split(np.arange(len(y)),test_size=.3,random_state=42,stratify=y)
    numeric=data.select_dtypes(include='number').columns.tolist()
    categorical=[c for c in data if c not in numeric]
    preprocessing=ColumnTransformer([
        ('numeric',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),numeric),
        ('category',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore')),categorical)])
    a=preprocessing.fit_transform(data.iloc[train]);b=preprocessing.transform(data.iloc[test])
    # Sensitive attributes are excluded from predictors. Reweighting is an offline
    # training intervention; sensitive metadata is not needed at inference.
    groups=sensitive.iloc[train].agg('|'.join,axis=1).to_numpy();target=y[train]
    weights=np.ones(len(train))
    for group in np.unique(groups):
        for label in [0,1]:
            mask=(groups==group)&(target==label)
            if mask.any():weights[mask]=np.mean(groups==group)*np.mean(target==label)/np.mean(mask)
    rows=[];overall=[]
    for variant,w in [('baseline',None),('reweighted',weights)]:
        model=LogisticRegression(max_iter=1000,random_state=42)
        model.fit(a,target,sample_weight=w);pred=model.predict(b)
        rows+=group_metrics(y[test],pred,sensitive.iloc[test],variant)
        overall.append(dict(variant=variant,accuracy=accuracy_score(y[test],pred)))
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'fairness_groups.csv',index=False)
    gaps=[]
    for (variant,attribute),g in frame.groupby(['variant','attribute']):
        gaps.append(dict(variant=variant,attribute=attribute,
                         demographic_parity_difference=g.positive_rate.max()-g.positive_rate.min(),
                         equalized_odds_difference=max(g.TPR.max()-g.TPR.min(),g.FPR.max()-g.FPR.min())))
    pd.DataFrame(gaps).to_csv(OUT/'fairness_gaps.csv',index=False)
    pd.DataFrame(overall).to_csv(OUT/'fairness_overall.csv',index=False)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    images();fairness()
