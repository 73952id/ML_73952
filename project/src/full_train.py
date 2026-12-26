"""Full FMA-small experiment; decisions are frozen on validation before test."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,Dataset
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,f1_score

from .audio import ROOT,prepare
from .model import FullGenreCNN
from .quantize import static_int8
from .pilot_train import selective

OUT=ROOT/'results/single_segment'


def write(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,default=str),encoding='utf-8')


class Features(Dataset):
    def __init__(self,path,indices,labels):
        self.data=np.load(path,mmap_mode='r')
        self.indices=np.asarray(indices)
        self.labels=np.asarray(labels)

    def __len__(self):return len(self.indices)

    def __getitem__(self,index):
        return torch.from_numpy(np.array(self.data[self.indices[index]],copy=True)),int(self.labels[index])


def loader(data,batch=32,shuffle=False,generator=None):
    return DataLoader(data,batch_size=batch,shuffle=shuffle,num_workers=0,generator=generator)


def probabilities(model,data):
    model.eval();values=[]
    with torch.inference_mode():
        for x,_ in loader(data):values.append(model(x).softmax(1).numpy())
    return np.concatenate(values)


def quality(probs,labels):
    return {'accuracy':float(accuracy_score(labels,probs.argmax(1))),
            'macro_f1':float(f1_score(labels,probs.argmax(1),average='macro',zero_division=0))}


def choose_threshold(probs,labels):
    confidence=probs.max(1);correct=probs.argmax(1)==labels;candidates=[]
    minimum=max(5,int(np.ceil(.05*len(labels))))
    for threshold in np.unique(confidence):
        accepted=confidence>=threshold
        if accepted.sum()>=minimum and correct[accepted].mean()>=.8:
            candidates.append((float(accepted.mean()),float(threshold)))
    return max(candidates)[1] if candidates else 1.01


def train_stats(data):
    sums=np.zeros(64,dtype=np.float64);squared=np.zeros(64,dtype=np.float64);count=0
    for x,_ in loader(data):
        values=x.numpy().astype(np.float64)
        sums+=values.sum(axis=(0,1,3));squared+=(values*values).sum(axis=(0,1,3))
        count+=len(values)*values.shape[-1]
    mean=sums/count;std=np.sqrt(np.maximum(squared/count-mean**2,1e-6))
    return mean.astype('float32'),std.astype('float32')


def augment(x):
    x=x.clone()
    for sample in x:
        width=int(torch.randint(0,9,()).item());start=int(torch.randint(0,64-width+1,()).item())
        sample[:,start:start+width,:]=0
        width=int(torch.randint(0,25,()).item());start=int(torch.randint(0,216-width+1,()).item())
        sample[:,:,start:start+width]=0
    return x


def benchmark(models,validation):
    samples=[validation[int(i)][0].unsqueeze(0) for i in np.linspace(0,len(validation)-1,8,dtype=int)]
    rows=[]
    with torch.inference_mode():
        for round_id in range(3):
            order=list(models);random.Random(42+round_id).shuffle(order)
            for name in order:
                for i in range(20):models[name](samples[i%8])
                for i in range(200):
                    x=samples[i%8];tick=time.perf_counter_ns();models[name](x)
                    rows.append({'variant':name,'round':round_id,'repetition':i,'latency_ms':(time.perf_counter_ns()-tick)/1e6})
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'latency_raw.csv',index=False)
    return {name:{'forward_p50_ms':float(np.percentile(frame.loc[frame.variant==name,'latency_ms'],50)),
                  'forward_p95_ms':float(np.percentile(frame.loc[frame.variant==name,'latency_ms'],95))} for name in models}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=40)
    parser.add_argument('--patience',type=int,default=10);args=parser.parse_args()
    torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42);random.seed(42)
    if (OUT/'full_complete.json').exists():
        print('Full experiment already complete; inspect results/single_segment/metrics.json. Use a separate run for a new study.',flush=True)
        return
    cache=json.loads((OUT/'cache_config.json').read_text())
    frame=pd.read_csv(OUT/'manifest.csv');genres=sorted(frame.genre.unique().tolist())
    assert len(genres)==8 and frame.track_id.is_unique
    artists={s:set(g.artist_id) for s,g in frame.groupby('split')}
    for a,b in [('training','validation'),('training','test'),('validation','test')]:assert not artists[a]&artists[b]
    labels=np.array([genres.index(name) for name in frame.genre])
    datasets={}
    for split in ['training','validation','test']:
        mask=(frame.split==split).to_numpy()
        datasets[split]=Features(ROOT/cache['features'],frame.loc[mask,'cache_index'].to_numpy(),labels[mask])
    training,validation,test=datasets['training'],datasets['validation'],datasets['test']
    # Small validation-only input bundle for measurements on the user's CPU.
    sample_indices=np.linspace(0,len(validation)-1,8,dtype=int)
    np.savez_compressed(OUT/'latency_inputs.npz',
                        features=np.stack([validation[int(i)][0].numpy() for i in sample_indices]),
                        track_ids=frame.loc[frame.split=='validation','track_id'].to_numpy()[sample_indices])
    mean,std=train_stats(training)
    contract={'seed':42,'epochs':args.epochs,'early_stop_patience':args.patience,'batch_size':32,
              'optimizer':'Adam','learning_rate':.001,'weight_decay':.0001,'threads':2,
              'normalization':'per mel-band mean/std on training only',
              'augmentation':'normalized-zero frequency mask width 0..8 and time mask width 0..24 per training image',
              'scheduler':'ReduceLROnPlateau validation macro-F1, factor .5, patience 3',
              'cache_fingerprint':cache['fingerprint'],
              'model_source_sha256':hashlib.sha256((ROOT/'src/model.py').read_bytes()).hexdigest()}
    write('training_config.json',contract)
    model=FullGenreCNN(mean,std)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=3)
    generator=torch.Generator().manual_seed(42);batches=loader(training,shuffle=True,generator=generator)
    checkpoint=ROOT/'data/full_training_checkpoint.pt'
    history=[];best_f1=-1.;best_epoch=0;best_state=None;first_epoch=1;elapsed=0.
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if saved['contract']!=contract:raise ValueError('Checkpoint settings differ; preserve it and use a separate run.')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        history=saved['history'];best_f1=saved['best_f1'];best_epoch=saved['best_epoch'];best_state=saved['best_state']
        first_epoch=saved['epoch']+1;elapsed=saved['training_seconds']
        torch.set_rng_state(saved['rng']);generator.set_state(saved['loader_rng'])
        print('Resuming after epoch',saved['epoch'],flush=True)
    for epoch in range(first_epoch,args.epochs+1):
        if best_epoch and epoch-best_epoch>args.patience:break
        tick=time.perf_counter();model.train();total_loss=0.;correct=0
        for x,y in batches:
            optimizer.zero_grad(set_to_none=True)
            logits=model.network(augment(model.normalize(x)))
            loss=nn.functional.cross_entropy(logits,y);loss.backward();optimizer.step()
            total_loss+=float(loss.detach())*len(y);correct+=int((logits.detach().argmax(1)==y).sum())
        probs=probabilities(model,validation);score=quality(probs,validation.labels)
        seconds=time.perf_counter()-tick;elapsed+=seconds
        row={'epoch':epoch,'train_loss':total_loss/len(training),'train_accuracy':correct/len(training),
             'validation_accuracy':score['accuracy'],'validation_macro_f1':score['macro_f1'],
             'learning_rate':optimizer.param_groups[0]['lr'],'epoch_seconds':seconds}
        history.append(row);scheduler.step(score['macro_f1'])
        if score['macro_f1']>best_f1:
            best_f1=score['macro_f1'];best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
        saved={'contract':contract,'epoch':epoch,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
               'scheduler':scheduler.state_dict(),'history':history,'best_f1':best_f1,'best_epoch':best_epoch,
               'best_state':best_state,'training_seconds':elapsed,'rng':torch.get_rng_state(),'loader_rng':generator.get_state()}
        temporary=checkpoint.with_suffix('.tmp');torch.save(saved,temporary);temporary.replace(checkpoint)
        pd.DataFrame(history).to_csv(OUT/'history.csv',index=False);print(json.dumps(row),flush=True)
    model.load_state_dict(best_state);model.eval()
    print('Selected epoch',best_epoch,'by validation macro-F1',best_f1,flush=True)
    (OUT/'models').mkdir(exist_ok=True)
    torch.jit.script(model).save(str(OUT/'models/fp32.pt'))
    positions=np.sort(np.random.default_rng(42).choice(len(training),min(500,len(training)),replace=False))
    calibration=Features(ROOT/cache['features'],training.indices[positions],training.labels[positions])
    frame.loc[frame.split=='training'].iloc[positions].to_csv(OUT/'calibration_rows.csv',index=False)
    print('Calibrating static INT8 on',len(calibration),'training examples',flush=True)
    quantized=static_int8(model,loader(calibration,batch=16))
    torch.jit.script(quantized).save(str(OUT/'models/int8.pt'))
    models={name:torch.jit.load(str(OUT/f'models/{name}.pt')).eval() for name in ['fp32','int8']}
    example=validation[0][0].unsqueeze(0)
    with torch.inference_mode():
        assert torch.allclose(model(example),models['fp32'](example),atol=1e-5,rtol=1e-4)
        assert torch.allclose(quantized(example),models['int8'](example),atol=1e-5,rtol=1e-4)
    timings=benchmark(models,validation);decisions={}
    for name,deployed in models.items():
        probs=probabilities(deployed,validation);threshold=choose_threshold(probs,validation.labels)
        decisions[name]={**quality(probs,validation.labels),'threshold':threshold,
                         'selective':selective(probs,validation.labels,threshold),**timings[name],
                         'artifact':f'results/single_segment/models/{name}.pt','model_bytes':(OUT/f'models/{name}.pt').stat().st_size}
    q,f=decisions['int8'],decisions['fp32']
    quant_ok=q['macro_f1']>=f['macro_f1']-.02 and q['forward_p95_ms']<=50 and q['model_bytes']<=5_000_000
    if f['selective']['target_met'] and not q['selective']['target_met']:quant_ok=False
    selected='int8' if quant_ok else 'fp32'
    write('full_selection.json',{'best_epoch':best_epoch,'validation':decisions,'selected_variant':selected,
          'policy':'Prefer INT8 if validation macro-F1 drop <=.02, p95 <=50ms, size <=5MB; preserve a selective target met by FP32.',
          'test_used_for_selection':False,'frozen_before_test_utc':pd.Timestamp.now(tz='UTC').isoformat()})
    print('Frozen selection:',selected,json.dumps(decisions),flush=True)
    test_frame=frame.loc[frame.split=='test'].copy()
    pilot_ids=set(pd.read_csv(ROOT/'results/pilot/manifest.csv').query("split == 'test'").track_id)
    unseen=~test_frame.track_id.isin(pilot_ids).to_numpy();comparisons=[];all_metrics={}
    for name,deployed in models.items():
        probs=probabilities(deployed,test);threshold=decisions[name]['threshold']
        metrics={'scope':'Full FMA-small, all decodable tracks in the official split','requested_tracks':cache['requested_tracks'],
                 'usable_tracks':len(frame),'seed':42,'split_sizes':{s:len(d) for s,d in datasets.items()},
                 **quality(probs,test.labels),'threshold':threshold,'variant':name,
                 'validation_quality':{k:decisions[name][k] for k in ['accuracy','macro_f1']},
                 'validation_selective':decisions[name]['selective'],'test_selective':selective(probs,test.labels,threshold),
                 'model_bytes':decisions[name]['model_bytes'],**timings[name],
                 'model_size_limit_met':decisions[name]['model_bytes']<=5_000_000,'latency_limit_met':timings[name]['forward_p95_ms']<=50,
                 'training_seconds':elapsed,'best_epoch':best_epoch,'pilot_test_overlap':int((~unseen).sum()),
                 'test_rows_not_in_pilot':{'rows':int(unseen.sum()),**quality(probs[unseen],test.labels[unseen]),
                                          'selective':selective(probs[unseen],test.labels[unseen],threshold)},
                 'latency_protocol':{'device':'CPU','batch_size':1,'threads':2,'warmup_per_round':20,'repeats_per_round':200,'rounds':3,'input':[1,1,64,216],'includes_preprocessing':False},
                 'python':platform.python_version(),'torch':str(torch.__version__),'processor':platform.processor()}
        write(f'metrics_{name}.json',metrics);all_metrics[name]=metrics
        predictions=test_frame.copy();predictions['predicted_genre']=[genres[i] for i in probs.argmax(1)]
        predictions['confidence']=probs.max(1);predictions['status']=np.where(probs.max(1)>=threshold,'auto_tag','needs_review')
        predictions['appeared_in_pilot_test']=~unseen;predictions.to_csv(OUT/f'test_predictions_{name}.csv',index=False)
        pd.DataFrame(confusion_matrix(test.labels,probs.argmax(1),labels=range(8)),index=genres,columns=genres).to_csv(OUT/f'confusion_matrix_{name}.csv')
        write(f'classification_report_{name}.json',classification_report(test.labels,probs.argmax(1),labels=range(8),target_names=genres,output_dict=True,zero_division=0))
        comparisons.append({'variant':name,**quality(probs,test.labels),'validation_macro_f1':decisions[name]['macro_f1'],
                            'model_bytes':metrics['model_bytes'],**timings[name],'threshold':threshold,
                            'auto_coverage':metrics['test_selective']['coverage'],'auto_accuracy':metrics['test_selective']['accuracy_among_accepted'],
                            'auto_target_met':metrics['test_selective']['target_met'],'selected':name==selected})
        print(name,json.dumps(metrics),flush=True)
    pd.DataFrame(comparisons).to_csv(OUT/'comparison.csv',index=False)
    # Selection was fixed before test; do not choose by these test numbers.
    metrics=all_metrics[selected];shutil.copy2(OUT/f'models/{selected}.pt',OUT/'genre_cnn.pt')
    write('model_config.json',{'genres':genres,'threshold':decisions[selected]['threshold'],'seed':42,'threads':2,
          'artifact':f'results/single_segment/models/{selected}.pt','selected_variant':selected,'backend':'fbgemm' if selected=='int8' else 'CPU',
          'training_scope':f'Full FMA-small: {len(frame)} usable tracks in official splits','segment_seconds':5,'segment_position':'center','best_epoch':best_epoch,
          'variants':{name:{'artifact':d['artifact'],'threshold':d['threshold'],'dtype':name} for name,d in decisions.items()}})
    for stem,suffix in [('test_predictions','csv'),('confusion_matrix','csv'),('classification_report','json')]:
        shutil.copy2(OUT/f'{stem}_{selected}.{suffix}',OUT/f'{stem}.{suffix}')
    e2e=[]
    for row in test_frame.itertuples():
        tick=time.perf_counter();feature,timing=prepare(ROOT/row.path);start=time.perf_counter()
        with torch.inference_mode():models[selected](feature.unsqueeze(0))
        timing.update(track_id=int(row.track_id),forward_ms=(time.perf_counter()-start)*1000,total_ms=(time.perf_counter()-tick)*1000);e2e.append(timing)
    pd.DataFrame(e2e).to_csv(OUT/'timings.csv',index=False)
    metrics['end_to_end_p95_ms']=float(np.percentile([r['total_ms'] for r in e2e],95));write('metrics.json',metrics)
    write('full_complete.json',{'completed_utc':pd.Timestamp.now(tz='UTC').isoformat(),'selected_variant':selected,
          'training_contract':contract,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'model_sha256':hashlib.sha256((OUT/'genre_cnn.pt').read_bytes()).hexdigest()})
    print('Full experiment complete; selected',selected,flush=True)


if __name__=='__main__':main()
