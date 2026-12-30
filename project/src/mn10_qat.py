"""One fixed full-backbone QAT run; real INT8 validation, never test."""
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.ao.quantization import get_default_qat_qconfig_mapping
from torch.ao.quantization.quantize_fx import prepare_qat_fx, convert_fx
from torch.ao.nn.intrinsic.qat import freeze_bn_stats
from sklearn.metrics import f1_score

from .data import ROOT, GENRES, manifest, sampling_weights
from .mn10_student import MN10Student
from .mn10_prepare import sha256
from .distill_features import threshold_for_goal
from .evaluate import metrics

OUT = ROOT / 'results/mn10_qat'
DATA = ROOT / 'data/mn10_qat'
SOURCE_SHA = '20ff2257075ba3cfd949ddc4bea4f7abd5975a58d35eb22c7b72d48fb49ba058'
PROTOCOL = dict(max_epochs=5, patience=2, seed=42, batch_size=8, threads=4,
    optimizer='AdamW', learning_rate=1e-5, weight_decay=1e-4,
    objective='cross entropy with label_smoothing=0.05', label_smoothing=.05,
    trainable='all convolution/SE layers and original head; BN running statistics frozen',
    precision='FX fbgemm QAT backbone INT8; spatial pooling, clip averaging and original head FP32',
    observers='moving-average training-only; frozen after epoch1',
    initialization='32 fixed training tracks, no weight updates',
    selection='real converted INT8 top400 correct, ties by macro-F1; whole confidence boundary required',
    sampler='existing genre/artist/track-balanced with replacement',
    threshold_rule='maximum whole-tie validation coverage with precision>=80%, min40',
    source_weights_sha256=SOURCE_SHA, test_used=False, automatic_retry=False)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


class QATStudent(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x):
        n, clips = x.shape[:2]
        z = self.backbone(x.flatten(0, 1).contiguous(memory_format=torch.channels_last))
        z = z.mean(dim=(-2, -1)).reshape(n, clips, self.head[0].normalized_shape[0]).mean(1)
        return self.head(z)


def prepare(source):
    backbone = nn.Sequential(*copy.deepcopy(source.prefix).children(),
                             *copy.deepcopy(source.tail).children()).train()
    backbone.requires_grad_(True)
    example = torch.zeros(3, 1, 64, 500).contiguous(memory_format=torch.channels_last)
    prepared = prepare_qat_fx(backbone, get_default_qat_qconfig_mapping('fbgemm'), (example,))
    model = QATStudent(prepared, copy.deepcopy(source.head)).train()
    model.requires_grad_(True)
    freeze_statistics(model)
    return model


def freeze_statistics(model):
    model.apply(freeze_bn_stats)
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def convert(model):
    result = QATStudent(convert_fx(copy.deepcopy(model.backbone).eval()), copy.deepcopy(model.head).eval()).eval()
    count = sum(isinstance(m, torch.ao.nn.quantized.Conv2d) for m in result.modules())
    if count != 46:
        raise ValueError(f'Expected 46 real INT8 convolutions, got {count}')
    return result


def predict(model, cache, indices):
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(np.array(cache[indices[i:i+8]], copy=True))).softmax(1).numpy()
                               for i in range(0, len(indices), 8)])


def score(p, y):
    order = np.argsort(-p.max(1), kind='stable')
    whole = bool(p.max(1)[order[399]] != p.max(1)[order[400]])
    correct = int((p.argmax(1)[order[:400]] == y[order[:400]]).sum())
    f1 = float(f1_score(y, p.argmax(1), labels=np.arange(8), average='macro', zero_division=0))
    return (correct if whole else -1, f1), dict(top400_correct=correct, top400_accuracy=correct/400,
        whole_tie_boundary=whole, validation_macro_f1=f1, validation_accuracy=float((p.argmax(1)==y).mean()))


def run():
    OUT.mkdir(exist_ok=True)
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
    prep = json.loads((OUT/'cache_complete.json').read_text())
    assert not prep['test_processed'] and sha256(DATA/'mels.npy')==prep['cache_sha256']
    cache = np.load(DATA/'mels.npy', mmap_mode='r', allow_pickle=False)
    assert cache.shape==(7194,3,1,64,500) and cache.dtype==np.float32
    labels = torch.tensor([GENRES.index(g) for g in frame.genre])
    source = MN10Student(DATA/'pretrained.pt').eval()
    source.load_state_dict(torch.load(source_path, map_location='cpu', weights_only=True))
    source.requires_grad_(False)
    model = prepare(source)
    del source
    protected = {p.relative_to(ROOT).as_posix():sha256(p) for p in (ROOT/'results').rglob('*.pt') if OUT not in p.parents}
    write(OUT/'preserved_models.json', protected)
    write(OUT/'fit_started.json', PROTOCOL)
    # Initialize only quantization observers, using train inputs exclusively.
    with torch.no_grad():
        for i in range(0,32,8):
            model(torch.from_numpy(np.array(cache[train[i:i+8]],copy=True)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    weights = sampling_weights(frame.iloc[train])
    best_key=(-1,-1.)
    best_epoch=0
    history=[]
    start=time.perf_counter()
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
            loss=nn.functional.cross_entropy(model(x),labels[idx],label_smoothing=.05)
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
        p=predict(real,cache,valid)
        key,report=score(p,labels[valid].numpy())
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
            np.save(OUT/'validation_probabilities.npy',p)
            write(OUT/'selected_epoch.json',report)
        del real
        if epoch-best_epoch>=2:
            break
    p=np.load(OUT/'validation_probabilities.npy',allow_pickle=False)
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
    script=torch.jit.load(str(OUT/'model.pt')).eval()
    speed=benchmark(script,cache[valid])
    write(OUT/'runner_latency.json',speed)
    assert all(sha256(ROOT/name)==digest for name,digest in protected.items())
    write(OUT/'complete.json',dict(status='complete',test_used=False,old_models_unchanged=True,
        model_sha256=sha256(OUT/'model.pt'),validation=result,runner_resources=speed,
        local_laptop_latency_pending=True,source_sha256=SOURCE_SHA))


def benchmark(script, cache):
    import platform
    torch.set_num_threads(2)
    xs=[torch.from_numpy(np.array(cache[i:i+1],copy=True)) for i in np.linspace(0,len(cache)-1,8,dtype=int)]
    values=[]
    with torch.inference_mode():
        for i in range(30):script(xs[i%8]).softmax(1)
        for i in range(600):
            tick=time.perf_counter_ns();script(xs[i%8]).softmax(1);values.append((time.perf_counter_ns()-tick)/1e6)
    size=(OUT/'model.pt').stat().st_size
    return dict(p95_ms=float(np.percentile(values,95)),p50_ms=float(np.percentile(values,50)),calls=600,warmups=30,
        threads=2,model_bytes=size,size_limit_met=size<=5_000_000,latency_limit_met=float(np.percentile(values,95))<=50,
        platform=platform.platform(),processor=platform.processor(),test_used=False,
        scope='all3 ready spectrograms; full network and softmax; decode/mel excluded')


if __name__=='__main__':
    import os
    if os.getenv('GITHUB_REF') == 'refs/heads/codex/project-mn10-kd-qat-once':
        if os.getenv('GITHUB_RUN_ATTEMPT') != '1':
            raise RuntimeError('One MN10 KD-QAT attempt allowed')
        from .mn10_kd_qat import run as distill_once
        distill_once()
    elif os.getenv('GITHUB_REF') == 'refs/heads/codex/project-mn05-once':
        if os.getenv('GITHUB_RUN_ATTEMPT') != '1':
            raise RuntimeError('MN05 is limited to one attempt')
        from .mn05_distill import main
        main()
    else:
        run()
