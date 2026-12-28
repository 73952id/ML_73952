"""One fixed bounded layer-aware teacher run, train/validation only."""
import json
import hashlib
import copy
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from .data import ROOT,GENRES,manifest,sampling_weights
from .teacher_layerwise import LayerHead
from .teacher_head import select_threshold,wilson_lower,gate
from .evaluate import metrics


def main():
    out=ROOT/'results/teacher/final_replay';out.mkdir(parents=True,exist_ok=True)
    if (out/'fit_started.json').exists():
        raise RuntimeError('One-run guard')
    torch.manual_seed(42);np.random.seed(42);torch.set_num_threads(4)
    frame=manifest().query("split in ['training','validation']").sort_values('track_id').reset_index(drop=True)
    cache=ROOT/'data/mert_layer_features/train_validation.npz'
    receipt=json.loads((ROOT/'results/teacher/layer_extraction_complete.json').read_text())
    assert hashlib.sha256(cache.read_bytes()).hexdigest()==receipt['feature_cache_sha256']
    with np.load(cache,allow_pickle=False) as data:
        assert np.array_equal(data['track_ids'],frame.track_id)
        x=torch.from_numpy(data['features'].copy())
    assert tuple(x.shape)==(7194,3,13,768) and torch.isfinite(x).all()
    mask=frame.split.eq('training').to_numpy();train=np.flatnonzero(mask);valid=np.flatnonzero(~mask)
    assert len(train)==6394 and len(valid)==800 and frame.iloc[valid].split.eq('validation').all()
    y=torch.tensor([GENRES.index(v) for v in frame.genre])
    weights=sampling_weights(frame[mask]);model=LayerHead()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    config=dict(seed=42,runs=1,max_epochs=37,patience=None,batch_size=128,optimizer='AdamW',lr=.001,weight_decay=.01,label_smoothing=.05,sampling='genre/artist/track balanced',selection='top400 correct count with macro-F1>=0.5438471552507352; strictly improve preserved319',test_used=False)
    (out/'fit_started.json').write_text(json.dumps(config,indent=2))
    baseline=ROOT/'.runtime/replay_baseline/layerwise'
    baseline_probabilities=np.load(baseline/'validation_probabilities.npy',allow_pickle=False)
    state=torch.load(baseline/'head.pt',map_location='cpu',weights_only=True)
    best=319;best_epoch=29;history=[];start=time.perf_counter();reproduced=False
    def predict():
        model.eval()
        with torch.inference_mode():
            return torch.cat([model(x[valid[i:i+128]]).softmax(1) for i in range(0,len(valid),128)]).numpy()
    for epoch in range(1,38):
        model.train();draw=torch.multinomial(weights,len(train),replacement=True).numpy();total=0.
        for i in range(0,len(draw),128):
            idx=train[draw[i:i+128]];optimizer.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model(x[idx]),y[idx],label_smoothing=.05)
            loss.backward();optimizer.step();total+=float(loss.detach())*len(idx)
        p=predict();score=float(f1_score(y[valid].numpy(),p.argmax(1),labels=np.arange(8),average='macro',zero_division=0))
        order=np.argsort(-p.max(1),kind='stable');correct400=int((p.argmax(1)[order[:400]]==y[valid].numpy()[order[:400]]).sum())
        whole_tie=bool(p.max(1)[order[399]]!=p.max(1)[order[400]])
        if epoch==29:
            np.testing.assert_allclose(p,baseline_probabilities,atol=1e-6,rtol=1e-5,err_msg='Replay not reproducible; retain79.75%')
            reproduced=True
        history.append(dict(epoch=epoch,train_loss=total/len(train),validation_macro_f1=score,top400_correct=correct400,whole_tie_boundary=whole_tie))
        (out/'history.json').write_text(json.dumps(history,indent=2))
        if score>=.5438471552507352 and whole_tie and correct400>best:
            best=correct400;best_epoch=epoch;state=copy.deepcopy(model.state_dict())
            torch.save(state,out/'unapproved_candidate.pt')
        print(json.dumps(history[-1]),flush=True)
    assert reproduced and len(history)==37
    torch.save(state,out/'head.pt')
    model.load_state_dict(state);p=predict();labels=y[valid].numpy();threshold=select_threshold(p,labels)
    result=metrics(p,labels,threshold);accepted=p.max(1)>=threshold;k=int((p.argmax(1)[accepted]==labels[accepted]).sum())
    result.update(threshold=threshold,accepted_correct=k,accepted_accuracy_wilson_95_lower=float(wilson_lower(k,result['accepted'])) if result['accepted'] else None,best_epoch=best_epoch,epochs=len(history),training_seconds=time.perf_counter()-start,test_used=False,distillation_started=False,reproduced_epoch29=reproduced,improved_over_7975=bool(best>319),quality_experiments_finished=True)
    result['validation_gate_passed']=gate(result,.5438471552507352)
    order=np.argsort(-p.max(1),kind='stable');top=order[:400]
    result['top400']=dict(correct=int((p.argmax(1)[top]==labels[top]).sum()),total=400,accuracy=float((p.argmax(1)[top]==labels[top]).mean()),whole_tie_boundary=bool(p.max(1)[order[399]]!=p.max(1)[order[400]]))
    np.save(out/'validation_probabilities.npy',p)
    val=frame.iloc[valid][['track_id','artist_id','split','genre']].copy();val['predicted_genre']=[GENRES[i] for i in p.argmax(1)];val['confidence']=p.max(1);val['correct']=p.argmax(1)==labels;val['accepted']=accepted
    val.to_csv(out/'validation_predictions.csv',index=False);val.iloc[top].to_csv(out/'top400_predictions.csv',index=False)
    (out/'validation_metrics.json').write_text(json.dumps(result,indent=2))
    (out/'complete.json').write_text(json.dumps(dict(status='passed' if result['validation_gate_passed'] else 'failed_gate_stop',config=config,learned_layer_weights=model.layer_logits.detach().softmax(0).tolist(),test_used=False,distillation_started=False,reproduced_epoch29=reproduced,improved_over_7975=bool(best>319),quality_experiments_finished=True),indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as e:
        out=ROOT/'results/teacher/final_replay';out.mkdir(parents=True,exist_ok=True)
        (out/'failure.json').write_text(json.dumps({'error':str(e),'fallback':'Preserved79.75% head remains authoritative','automatic_retry':False},indent=2));raise
