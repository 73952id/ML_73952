"""Single artist-held-out MN05 distillation with a final QAT phase."""
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.model_selection import GroupShuffleSplit

from .data import ROOT, GENRES, manifest, sampling_weights
from .mn10_student import MN10Student
from .mn10_qat import SOURCE_SHA, sha256, write, prepare, freeze_statistics, convert, predict
from .mn05_student import Student, WEIGHTS_URL, WEIGHTS_SHA
from .distill_features import threshold_for_goal
from .evaluate import metrics
from .runner_preflight import download

DATA = ROOT/'data/mn10_qat'
OUT = ROOT/'results/mn10_qat/mn05'
GATE = ROOT/'results/mn05_speed_gate/gate.json'


def partitions(frame):
    train = np.flatnonzero(frame.split.eq('training'))
    validation = np.flatnonzero(frame.split.eq('validation'))
    split = GroupShuffleSplit(n_splits=1, test_size=.10, random_state=42)
    a, b = next(split.split(train, groups=frame.iloc[train].artist_id))
    fit, stop = train[a], train[b]
    assert len(train)==6394 and len(validation)==800
    assert not set(frame.iloc[fit].artist_id) & set(frame.iloc[stop].artist_id)
    assert all(set(frame.iloc[idx].genre)==set(GENRES) for idx in (fit,stop,validation))
    return fit, stop, validation


def tensor(cache, idx):
    return torch.from_numpy(np.array(cache[idx], copy=True))


def objective(logits, labels, teacher):
    temperature = 3.
    ce = F.cross_entropy(logits, labels, label_smoothing=.05)
    kl = F.kl_div(F.log_softmax(logits/temperature,dim=1),
                  F.softmax(teacher/temperature,dim=1), reduction='batchmean')
    return .5*ce + .5*temperature**2*kl


def main():
    gate = json.loads(GATE.read_text())
    if not (gate['speed_gate_passed'] and gate['p95_ms']<=40 and gate['calls']==800):
        raise RuntimeError('MN05 speed gate failed')
    OUT.mkdir(exist_ok=True)
    if (OUT/'fit_started.json').exists():
        raise RuntimeError('Single MN05 run already started')
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.quantized.engine='fbgemm'
    frame=manifest().query("split in ['training','validation']").sort_values('track_id').reset_index(drop=True)
    fit, stop, valid=partitions(frame)
    assert np.array_equal(np.load(DATA/'track_ids.npy',allow_pickle=False),frame.track_id)
    prep=json.loads((OUT.parent/'cache_complete.json').read_text())
    assert not prep['test_processed'] and sha256(DATA/'mels.npy')==prep['cache_sha256']
    cache=np.load(DATA/'mels.npy',mmap_mode='r',allow_pickle=False)
    assert cache.shape==(7194,3,1,64,500)
    checkpoint=ROOT/'.runtime/qat_source/weights.pt'
    assert sha256(checkpoint)==SOURCE_SHA
    student_file=DATA/'mn05.pt'
    download(WEIGHTS_URL,student_file)
    student=Student(student_file)
    with torch.inference_mode():
        assert student.eval()(tensor(cache,fit[:1])).shape == (1,8)
    teacher=MN10Student(DATA/'pretrained.pt')
    teacher.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    teacher.eval().requires_grad_(False)
    y=torch.tensor([GENRES.index(g) for g in frame.genre])
    policy=dict(seed=42,training=len(fit),early_stopping=len(stop),validation=len(valid),
                teacher='MN10 FP32',teacher_sha256=SOURCE_SHA,pretrained_sha256=WEIGHTS_SHA,
                gate=gate,temperature=3,objective='half CE, half T squared KL',
                epochs_max=10,qat_start=6,patience_int8=2,selection='inner artist holdout top half correct, then CE',
                selection_scope='holdout excluded from student updates; teacher previously trained on official train',
                automatic_retry=False,test_used=False,threshold='validation once after checkpoint selection')
    split=frame[['track_id','artist_id','split']].copy()
    split['role']='validation'
    split.loc[fit,'role']='student_fit'
    split.loc[stop,'role']='early_stop'
    split.to_csv(OUT/'split.csv',index=False)
    write(OUT/'fit_started.json',policy)
    start=time.monotonic()
    targets=torch.zeros(len(frame),8)
    with torch.inference_mode():
        for i in range(0,len(fit),16):
            idx=fit[i:i+16]
            targets[idx]=teacher(tensor(cache,idx))
            if i%800==0:print('Teacher targets',i,'/',len(fit),flush=True)
    del teacher
    student.prefix.requires_grad_(False)
    weights=sampling_weights(frame.iloc[fit])
    history=[]
    best=None
    for epoch in range(1,11):
        if epoch==1:
            model=student
            optimizer=torch.optim.AdamW([dict(params=model.tail.parameters(),lr=3e-5),
                                         dict(params=model.head.parameters(),lr=8e-4)],weight_decay=1e-4)
        if epoch==6:
            model=prepare(student.eval())
            with torch.no_grad():
                for j in range(0,32,8):
                    model(tensor(cache,fit[j:j+8]))
            optimizer=torch.optim.AdamW([dict(params=model.backbone.parameters(),lr=1e-5),
                                         dict(params=model.head.parameters(),lr=5e-5)],weight_decay=1e-4)
        model.train()
        freeze_statistics(model)
        if epoch<=5:
            model.prefix.eval()
        elif epoch>6:
            model.apply(torch.ao.quantization.disable_observer)
        draw=fit[torch.multinomial(weights,len(fit),replacement=True).numpy()]
        total=0.
        for i in range(0,len(draw),8):
            idx=draw[i:i+8]
            optimizer.zero_grad(set_to_none=True)
            loss=objective(model(tensor(cache,idx)),y[idx],targets[idx])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            total+=float(loss.detach())*len(idx)
            if i%800==0:print('MN05',epoch,i,'/',len(draw),flush=True)
        report=dict(epoch=epoch,loss=total/len(draw),elapsed_seconds=time.monotonic()-start)
        if epoch>=6:
            candidate=convert(model)
            probs=predict(candidate,cache,stop)
            order=np.argsort(-probs.max(1),kind='stable')[:len(stop)//2]
            truth=y[stop].numpy()
            correct=int((probs[order].argmax(1)==truth[order]).sum())
            ce=float(-np.log(probs[np.arange(len(stop)),truth].clip(1e-10)).mean())
            report.update(inner_top_half_correct=correct,inner_ce=ce)
            if best is None or (correct,-ce)>best:
                best=(correct,-ce)
                selected=epoch
                sample=tensor(cache,fit[:1])
                with torch.inference_mode():
                    frozen=torch.jit.freeze(torch.jit.trace(candidate,sample))
                    torch.testing.assert_close(frozen(sample),candidate(sample))
                    frozen.save(str(OUT/'model.pt'))
                torch.save(model.state_dict(),OUT/'qat_weights.pt')
                write(OUT/'selected_epoch.json',report)
        history.append(report)
        write(OUT/'history.json',history)
        print(json.dumps(report),flush=True)
        if best is not None and epoch-selected>=2:
            break
    script=torch.jit.load(str(OUT/'model.pt')).eval()
    probabilities=predict(script,cache,valid)
    labels=y[valid].numpy()
    cutoff=threshold_for_goal(probabilities,labels)
    result=metrics(probabilities,labels,cutoff)
    order=np.argsort(-probabilities.max(1),kind='stable')
    result.update(top400_correct=int((probabilities[order[:400]].argmax(1)==labels[order[:400]]).sum()),
                  threshold=cutoff,epoch=selected,epochs=len(history),test_used=False,
                  model_bytes=(OUT/'model.pt').stat().st_size,model_sha256=sha256(OUT/'model.pt'))
    np.save(OUT/'validation_probabilities.npy',probabilities)
    write(OUT/'validation_metrics.json',result)
    write(OUT/'complete.json',dict(status='complete',validation=result,test_used=False,local_latency_pending=True))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
