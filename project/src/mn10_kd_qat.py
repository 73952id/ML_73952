"""One MN10 QAT with a frozen FP32 teacher and artist-held-out early stopping."""
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import GroupShuffleSplit

from .data import ROOT, GENRES, manifest, sampling_weights
from .mn10_student import MN10Student
from .mn10_prepare import sha256
from .distill_features import threshold_for_goal
from .evaluate import metrics

from .mn10_qat import (DATA, SOURCE_SHA, PROTOCOL, prepare, freeze_statistics,
                       convert, predict, write, score)

OUT = ROOT / 'results/mn10_qat/mn10_kd'
POLICY = dict(PROTOCOL, objective='0.5 smoothed CE + 0.5 * T**2 * KL(teacher || student)',
              temperature=3., teacher='frozen FP32 MN10 in eval mode, logits cached for fit tracks only',
              selection='converted INT8 correct in most confident half of inner stop tracks, ties by macro-F1',
              validation='single pass with selected saved export after selection; no external evaluation',
              source_exposure='FP32 source previously saw official train including early-stop artists',
              adoption='local validation >=330/400 and >=80% at >=50% coverage; size<=5MB, laptop p95<=50ms',
              automatic_activation=False)


def partitions(frame):
    train = np.flatnonzero(frame.split.eq('training'))
    validation = np.flatnonzero(frame.split.eq('validation'))
    split = GroupShuffleSplit(n_splits=1, test_size=.10, random_state=42)
    a, b = next(split.split(train, groups=frame.iloc[train].artist_id))
    fit, stop = train[a], train[b]
    assert len(train)==6394 and len(validation)==800
    assert not set(frame.iloc[fit].artist_id) & set(frame.iloc[stop].artist_id)
    assert all(set(frame.iloc[idx].genre)==set(GENRES) for idx in (fit,stop,validation))
    if len(fit)!=5728 or len(stop)!=666:
        raise ValueError('Unexpected artist partition')
    assert not set(frame.iloc[train].artist_id) & set(frame.iloc[validation].artist_id)
    return fit, stop, validation


def tensor(cache, idx):
    return torch.from_numpy(np.array(cache[idx], copy=True))


def kd_loss(logits, labels, teacher_logits):
    t = POLICY['temperature']
    hard = F.cross_entropy(logits, labels, label_smoothing=POLICY['label_smoothing'])
    soft = F.kl_div(F.log_softmax(logits/t, dim=1), F.softmax(teacher_logits.detach()/t, dim=1),
                    reduction='batchmean')
    return .5 * hard + .5 * t**2 * soft


def stop_score(probs, truth):
    from sklearn.metrics import f1_score
    n = len(truth)//2
    order = np.argsort(-probs.max(1),kind='stable')
    correct = int((probs.argmax(1)[order[:n]] == truth[order[:n]]).sum())
    macro = float(f1_score(truth,probs.argmax(1),labels=np.arange(8),average='macro',zero_division=0))
    return (correct,macro), dict(inner_top_half_correct=correct,inner_top_half_total=n,inner_macro_f1=macro)


def teacher_targets(teacher, cache, fit):
    targets = torch.zeros(len(cache),8)
    teacher.eval().requires_grad_(False)
    with torch.inference_mode():
        for i in range(0,len(fit),16):
            idx = fit[i:i+16]
            targets[idx] = teacher(tensor(cache,idx))
            if i % 800 == 0:
                print('FP32 training targets', i, '/',len(fit), flush=True)
    if not torch.isfinite(targets).all():
        raise ValueError('Nonfinite teacher logits')
    return targets


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'fit_started.json').exists():
        raise RuntimeError('One QAT already started; automatic restart is forbidden')
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)
    torch.backends.quantized.engine = 'fbgemm'
    source_path = ROOT/'.runtime/qat_source/weights.pt'
    assert sha256(source_path) == SOURCE_SHA
    frame = manifest().query("split in ['training','validation']").sort_values('track_id').reset_index(drop=True)
    train = np.flatnonzero(frame.split.eq('training'))
    valid = np.flatnonzero(frame.split.eq('validation'))
    assert len(train)==6394 and len(valid)==800
    assert np.array_equal(np.load(DATA/'track_ids.npy', allow_pickle=False), frame.track_id)
    prep = json.loads((OUT.parent/'cache_complete.json').read_text())
    assert not prep['test_processed'] and sha256(DATA/'mels.npy')==prep['cache_sha256']
    cache = np.load(DATA/'mels.npy', mmap_mode='r', allow_pickle=False)
    assert cache.shape==(7194,3,1,64,500) and cache.dtype==np.float32
    labels = torch.tensor([GENRES.index(g) for g in frame.genre])
    source = MN10Student(DATA/'pretrained.pt').eval()
    source.load_state_dict(torch.load(source_path, map_location='cpu', weights_only=True))
    source.requires_grad_(False)
    train,stop,valid = partitions(frame)
    model = prepare(source)
    protected = {p.relative_to(ROOT).as_posix():sha256(p) for p in (ROOT/'results').rglob('*.pt') if OUT not in p.parents}
    write(OUT/'preserved_models.json', protected)
    roles = frame[['track_id','artist_id','split','genre']].copy()
    roles['role']='validation'
    roles.loc[train,'role']='student_fit'
    roles.loc[stop,'role']='early_stop'
    roles.to_csv(OUT/'split.csv',index=False)
    write(OUT/'fit_started.json',dict(POLICY,training_tracks=len(train),early_stop_tracks=len(stop),
                                     validation_tracks=len(valid),early_stop_artists=int(frame.iloc[stop].artist_id.nunique())))
    start=time.perf_counter()
    targets=teacher_targets(source,cache,train)
    del source
    # Initialize only quantization observers, using train inputs exclusively.
    with torch.no_grad():
        for i in range(0,32,8):
            model(torch.from_numpy(np.array(cache[train[i:i+8]],copy=True)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    weights = sampling_weights(frame.iloc[train])
    best_key=(-1,-1.)
    best_epoch=0
    history=[]
    for epoch in range(1,6):
        model.train()
        freeze_statistics(model)
        if epoch>1:
            model.apply(torch.ao.quantization.disable_observer)
        draw=train[torch.multinomial(weights,len(train),replacement=True).numpy()]
        total=0.
        for i in range(0,len(draw),8):
            idx=draw[i:i+8]
            optimizer.zero_grad(set_to_none=True)
            x=torch.from_numpy(np.array(cache[idx],copy=True))
            loss=kd_loss(model(x),labels[idx],targets[idx])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite QAT loss; no automatic retry')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            total+=float(loss.detach())*len(idx)
            if i%400==0:
                write(OUT/'progress.json',dict(epoch=epoch,tracks_seen=min(i+8,len(draw)),tracks_per_epoch=len(draw),seconds=time.perf_counter()-start,test_used=False))
                print('QAT',epoch,min(i+8,len(draw)),'/',len(draw),flush=True)
        real=convert(model)
        p=predict(real,cache,stop)
        key,report=stop_score(p,labels[stop].numpy())
        report.update(epoch=epoch,train_loss=total/len(draw),elapsed_seconds=time.perf_counter()-start)
        history.append(report)
        write(OUT/'history.json',history)
        print(json.dumps(report),flush=True)
        if key>best_key:
            best_key=key;best_epoch=epoch
            sample=torch.from_numpy(np.array(cache[train[:1]],copy=True))
            with torch.inference_mode():
                script=torch.jit.freeze(torch.jit.trace(real,sample))
                torch.testing.assert_close(script(sample),real(sample),atol=1e-5,rtol=1e-4)
                script.save(str(OUT/'model.pt'))
            torch.save(model.state_dict(),OUT/'qat_weights.pt')
            np.save(OUT/'stop_probabilities.npy',p)
            write(OUT/'selected_epoch.json',report)
        del real
        if epoch-best_epoch>=2:
            break
    script=torch.jit.load(str(OUT/'model.pt')).eval()
    p=predict(script,cache,valid)
    np.save(OUT/'validation_probabilities.npy',p)
    y=labels[valid].numpy()
    cutoff=threshold_for_goal(p,y)
    result=metrics(p,y,cutoff)
    _,detail=score(p,y)
    result.update(detail,threshold=cutoff,best_epoch=best_epoch,epochs=len(history),test_used=False)
    rows=frame.iloc[valid][['track_id','artist_id','split','genre']].copy()
    rows['predicted_genre']=[GENRES[k] for k in p.argmax(1)]
    rows['confidence']=p.max(1);rows['correct']=p.argmax(1)==y;rows['accepted']=p.max(1)>=cutoff
    rows.to_csv(OUT/'validation_predictions.csv',index=False)
    rows.iloc[np.argsort(-p.max(1),kind='stable')[:400]].to_csv(OUT/'validation_top400.csv',index=False)
    write(OUT/'validation_metrics.json',result)
    write(OUT/'config.json',dict(genres=GENRES,threshold=cutoff,positions=[.1,.5,.9],sample_rate=32000,n_mels=64,frames=500,clips=3,threads=2,quantized_engine='fbgemm',final_deployment_approved=False))
    assert all(sha256(ROOT/name)==digest for name,digest in protected.items())
    write(OUT/'complete.json',dict(status='complete',test_used=False,old_models_unchanged=True,
        model_sha256=sha256(OUT/'model.pt'),validation=result,model_bytes=(OUT/'model.pt').stat().st_size,
        local_laptop_latency_pending=True,source_sha256=SOURCE_SHA,automatic_activation=False))
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    run()
