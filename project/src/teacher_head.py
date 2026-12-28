"""One fixed training-only MERT head and the predeclared validation gate."""
import hashlib
import argparse
import json
import os
from pathlib import Path
import time
import warnings

import numpy as np
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, log_loss
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import ROOT, GENRES, manifest, sampling_weights
from .evaluate import metrics, validate_predictions
from .teacher_shards import manifest_identity

OUT = ROOT/'results/teacher/quality'


def wilson_lower(correct, total):
    n = np.asarray(total, dtype=float)
    p = np.asarray(correct, dtype=float)/n
    z = 1.96
    return (p+z*z/(2*n)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)


def select_threshold(probabilities, labels):
    """Maximum whole-tie coverage: >=85% empirical, Wilson >=80%, at least40."""
    validate_predictions(probabilities, labels)
    confidence = probabilities.max(1)
    order = np.argsort(-confidence,kind='stable')
    scores = confidence[order]
    n = np.arange(1,len(labels)+1)
    correct = np.cumsum(probabilities.argmax(1)[order] == labels[order])
    boundary = np.r_[scores[:-1] != scores[1:],True]
    allowed = np.flatnonzero(boundary & (n>=40) & (correct/n>=.85) & (wilson_lower(correct,n)>=.8))
    return float(scores[allowed[-1]]) if len(allowed) else 1.01


def gate(result, macro_f1_min):
    return bool(result['accepted']>=40 and result['coverage']>=.5
                and result['accuracy_among_accepted'] is not None
                and result['accuracy_among_accepted']>=.85
                and result['accepted_accuracy_wilson_95_lower']>=.8
                and result['macro_f1']>=macro_f1_min)


def artist_uncertainty(frame, probabilities, labels, threshold):
    """Supplementary artist-block bootstrap, fixed threshold; no retuning."""
    blocks = [np.flatnonzero(frame.artist_id.to_numpy()==artist) for artist in np.unique(frame.artist_id)]
    rng = np.random.default_rng(42)
    pred = probabilities.argmax(1)
    accepted = probabilities.max(1)>=threshold
    samples = {'accuracy':[], 'macro_f1':[], 'coverage':[], 'accuracy_among_accepted':[]}
    for _ in range(1000):
        idx = np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])
        mask = accepted[idx]
        samples['accuracy'].append(float((pred[idx]==labels[idx]).mean()))
        samples['macro_f1'].append(float(f1_score(labels[idx],pred[idx],labels=np.arange(8),average='macro',zero_division=0)))
        samples['coverage'].append(float(mask.mean()))
        if mask.any():
            samples['accuracy_among_accepted'].append(float((pred[idx][mask]==labels[idx][mask]).mean()))
    return dict(method='1000 artist-block bootstrap replicates, seed42, fixed validation threshold; descriptive selection-set uncertainty, not independent confirmation',
                artists=len(blocks),intervals_95={k:np.quantile(v,[.025,.975]).tolist() if v else None for k,v in samples.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--regularized',action='store_true',help='Run the one authorized C=0.001 correction in its separate guarded folder')
    args = parser.parse_args()
    OUT = ROOT/'results/teacher'/('regularized_head' if args.regularized else 'quality')
    C = .001 if args.regularized else .1
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'complete.json').exists() or (OUT/'fit_started.json').exists():
        raise RuntimeError('One-attempt guard: a head fit already started; inspect saved results, do not refit automatically')
    protocol = json.loads((ROOT/'results/teacher/protocol.json').read_text())
    extraction = json.loads((ROOT/'results/teacher/extraction_complete.json').read_text())
    cache = ROOT/'data/mert_features/train_validation.npz'
    if hashlib.sha256(cache.read_bytes()).hexdigest()!=extraction['feature_cache_sha256']:
        raise ValueError('Verified cache changed')
    frame = manifest().query("split in ['training','validation']").sort_values('track_id').reset_index(drop=True)
    with np.load(cache,allow_pickle=False) as data:
        x,ids = data['features'].astype(np.float64),data['track_ids'].copy()
        if str(data['manifest_identity'])!=manifest_identity(manifest()):
            raise ValueError('Feature/manifest identity mismatch')
    if not np.array_equal(ids,frame.track_id) or x.shape!=(7194,768) or not np.isfinite(x).all():
        raise ValueError('Feature mapping invalid')
    training = frame.split.eq('training').to_numpy()
    validation = frame.split.eq('validation').to_numpy()
    assert training.sum()==6394 and validation.sum()==800 and not frame.split.eq('test').any()
    train_frame, val_frame = frame[training].copy(),frame[validation].reset_index(drop=True)
    y = np.array([GENRES.index(genre) for genre in frame.genre])
    weights = sampling_weights(train_frame).numpy()
    weights /= weights.mean()
    # Protect the current deployed/baseline outputs from this offline experiment.
    baseline_files = [ROOT/'results'/name for name in ['model.pt','config.json','metrics.json','selection.json']]
    baseline_before = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in baseline_files}
    previous_files = list((ROOT/'results/teacher/quality').glob('*')) if args.regularized else []
    previous_before = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in previous_files if p.is_file()}
    settings = {'C':C,'solver':'lbfgs','max_iter':1000,'seed':42,'fits':1,'classes':GENRES,
                'sample_weights':'genre -> artist -> track, mean normalized to1',
                'train_rows':6394,'validation_rows':800,'feature_cache_sha256':extraction['feature_cache_sha256'],
                'training_only_scaler':True,'test_used':False}
    (OUT/'fit_started.json').write_text(json.dumps(settings,indent=2)+'\n')
    start = time.perf_counter()
    try:
        with threadpool_limits(limits=4),warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            scaler = StandardScaler().fit(x[training],sample_weight=weights)
            if args.regularized:
                with np.load(ROOT/'results/teacher/quality/head.npz',allow_pickle=False) as previous:
                    np.testing.assert_array_equal(scaler.mean_,previous['mean'])
                    np.testing.assert_array_equal(scaler.scale_,previous['scale'])
            head = LogisticRegression(C=C,solver='lbfgs',max_iter=1000,random_state=42)
            head.fit(scaler.transform(x[training]),y[training],sample_weight=weights)
            probabilities = head.predict_proba(scaler.transform(x[validation]))
            train_probabilities = head.predict_proba(scaler.transform(x[training]))
        fit_seconds = time.perf_counter()-start
        np.testing.assert_array_equal(head.classes_,np.arange(8))
        # Portable numeric parameters, no pickle or embedded input feature rows.
        np.savez_compressed(OUT/'head.npz',mean=scaler.mean_,scale=scaler.scale_,
                            coef=head.coef_,intercept=head.intercept_,classes=head.classes_)
        restored = softmax(((x[validation]-scaler.mean_)/scaler.scale_)@head.coef_.T+head.intercept_,axis=1)
        np.testing.assert_allclose(restored,probabilities,atol=1e-10,rtol=1e-8)
        np.save(OUT/'validation_probabilities.npy',probabilities)
        labels = y[validation]
        threshold = select_threshold(probabilities,labels)
        result = metrics(probabilities,labels,threshold)
        mask = probabilities.max(1)>=threshold
        correct_accepted = int((probabilities.argmax(1)[mask]==labels[mask]).sum())
        result['accepted_correct'] = correct_accepted
        result['accepted_accuracy_wilson_95_lower'] = float(wilson_lower(correct_accepted,result['accepted'])) if result['accepted'] else None
        result['threshold'] = threshold
        result['validation_gate_passed'] = gate(result,protocol['validation_rule']['advance_to_distillation_only_if']['macro_f1_min'])
        result['baseline_validation_macro_f1'] = protocol['validation_rule']['baseline_validation_macro_f1']
        result['macro_f1_improvement'] = result['macro_f1']-result['baseline_validation_macro_f1']
        result['fit_seconds'] = fit_seconds
        result['solver_iterations'] = head.n_iter_.tolist()
        result['test_evaluated'] = False
        result['distillation_started'] = False
        result['C'] = C
        result['training_accuracy'] = float((train_probabilities.argmax(1)==y[training]).mean())
        result['train_validation_accuracy_gap'] = result['training_accuracy']-result['accuracy']
        result['validation_mean_confidence'] = float(probabilities.max(1).mean())
        result['validation_negative_log_likelihood'] = float(log_loss(labels,probabilities,labels=np.arange(8)))
        ranked = np.argsort(-probabilities.max(1),kind='stable')
        top = ranked[:400]
        result['top400'] = dict(correct=int((probabilities.argmax(1)[top]==labels[top]).sum()),total=400,
                               accuracy=float((probabilities.argmax(1)[top]==labels[top]).mean()),coverage=.5,
                               empirical_80pct_met=bool((probabilities.argmax(1)[top]==labels[top]).mean()>=.8),
                               whole_tie_boundary=bool(probabilities.max(1)[ranked[399]]!=probabilities.max(1)[ranked[400]]))
        (OUT/'validation_metrics.json').write_text(json.dumps(result,indent=2)+'\n')
        pred = probabilities.argmax(1)
        val_frame['true_genre'] = val_frame.genre
        val_frame['predicted_genre'] = [GENRES[i] for i in pred]
        val_frame['confidence'] = probabilities.max(1)
        val_frame['accepted'] = mask
        val_frame['correct'] = pred==labels
        val_frame[['track_id','artist_id','split','true_genre','predicted_genre','confidence','accepted','correct']].to_csv(OUT/'validation_predictions.csv',index=False)
        val_frame.iloc[top][['track_id','artist_id','split','true_genre','predicted_genre','confidence','correct']].to_csv(OUT/'top400_predictions.csv',index=False)
        report = classification_report(labels,pred,labels=np.arange(8),target_names=GENRES,output_dict=True,zero_division=0)
        (OUT/'classification_report.json').write_text(json.dumps(report,indent=2)+'\n')
        import pandas as pd
        pd.DataFrame(confusion_matrix(labels,pred,labels=np.arange(8)),index=GENRES,columns=GENRES).rename_axis('true_genre').to_csv(OUT/'confusion_matrix.csv')
        genre_rows=[]
        for i,genre in enumerate(GENRES):
            rows = labels==i
            accepted_rows = rows & mask
            genre_rows.append(dict(genre=genre,total=int(rows.sum()),correct=int(((pred==labels)&rows).sum()),
                recall=float((pred[rows]==labels[rows]).mean()),accepted=int(accepted_rows.sum()),
                accepted_accuracy=float((pred[accepted_rows]==labels[accepted_rows]).mean()) if accepted_rows.any() else None))
        pd.DataFrame(genre_rows).to_csv(OUT/'per_genre.csv',index=False)
        (OUT/'artist_uncertainty.json').write_text(json.dumps(artist_uncertainty(val_frame,probabilities,labels,threshold),indent=2)+'\n')
        baseline_after = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in baseline_files}
        if baseline_before!=baseline_after:
            raise ValueError('Baseline files unexpectedly changed')
        if previous_before!={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in previous_files if p.is_file()}:
            raise ValueError('Previous teacher attempt unexpectedly changed')
        completion = dict(status='validation_gate_passed' if result['validation_gate_passed'] else 'validation_gate_failed_stop',
                          fits=1,baseline_unchanged=True,baseline_hashes=baseline_before,
                          settings=settings,head_sha256=hashlib.sha256((OUT/'head.npz').read_bytes()).hexdigest(),
                          test_evaluated=False,distillation_started=False,
                          previous_teacher_files_unchanged=True,previous_teacher_hashes=previous_before,
                          next_step='Freeze teacher and request one teacher test evaluation before distillation' if result['validation_gate_passed'] else 'Stop before test and distillation; do not retry models or thresholds')
        (OUT/'complete.json').write_text(json.dumps(completion,indent=2)+'\n')
        print(json.dumps(result,indent=2),flush=True)
    except BaseException as error:
        (OUT/'failure.json').write_text(json.dumps({'status':'failed','error':str(error),'automatic_retry':False},indent=2)+'\n')
        raise


if __name__=='__main__':
    main()
