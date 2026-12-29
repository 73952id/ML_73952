"""One fixed per-clip MERT feature distillation run; train/validation only."""
import copy
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from .data import ROOT, GENRES, manifest, sampling_weights
from .model import GenreCNN
from .student_candidate import StudentCNNV2
from .feature_distillation import forward_with_features, teacher_clip_features, feature_loss
from .distillation_loss_candidate import teacher_correct_only_kd
from .teacher_layerwise import LayerHead
from .teacher_head import wilson_lower
from .evaluate import metrics

def kd_loss(logits, teacher_logits, labels):
    hard = torch.nn.functional.cross_entropy(logits, labels, label_smoothing=0.05)
    soft = torch.nn.functional.kl_div(torch.log_softmax(logits / 4.0, 1), torch.softmax(teacher_logits.detach() / 4.0, 1), reduction='batchmean') * 16.0
    return 0.5 * hard + 0.5 * soft

def threshold_for_goal(p, y):
    confidence = p.max(1)
    order = np.argsort(-confidence, kind='stable')
    c = confidence[order]
    n = np.arange(1, len(y) + 1)
    k = np.cumsum(p.argmax(1)[order] == y[order])
    boundary = np.r_[c[:-1] != c[1:], True]
    eligible = np.flatnonzero(boundary & (n >= 40) & (k / n >= 0.8))
    return float(c[eligible[-1]]) if len(eligible) else 1.01
VARIANTS = {'features': ('student_feature_distillation', StudentCNNV2, False)}

def _run(variant):
    folder, student_class, labelaware = VARIANTS[variant]
    loss_function = teacher_correct_only_kd if labelaware else kd_loss
    out = ROOT / 'results' / folder
    out.mkdir(exist_ok=True)
    if (out / 'fit_started.json').exists():
        raise RuntimeError('One distillation run already started')
    frame = manifest().query("split in ['training','validation']").sort_values('track_id').reset_index(drop=True)
    arrays = []
    for folder, receipt, shape in [('student_mel_features', 'student_extraction_complete.json', (7194, 3, 1, 64, 216)), ('mert_layer_features', 'layer_extraction_complete.json', (7194, 3, 13, 768))]:
        path = ROOT / 'data' / folder / 'train_validation.npz'
        spec = json.loads((ROOT / 'results/teacher' / receipt).read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == spec['feature_cache_sha256']
        with np.load(path, allow_pickle=False) as data:
            assert np.array_equal(data['track_ids'], frame.track_id)
            value = torch.from_numpy(data['features'].copy())
            assert tuple(value.shape) == shape and torch.isfinite(value).all()
            arrays.append(value)
    x, teacher_x = arrays
    train = np.flatnonzero(frame.split.eq('training'))
    valid = np.flatnonzero(frame.split.eq('validation'))
    assert len(train) == 6394 and len(valid) == 800
    labels = torch.tensor([GENRES.index(v) for v in frame.genre])
    teacher_folder = ROOT / '.runtime/distillation_teacher/final_replay'
    teacher_metrics = json.loads((teacher_folder / 'validation_metrics.json').read_text())
    assert teacher_metrics['best_epoch'] == 30 and teacher_metrics['top400']['correct'] == 329 and teacher_metrics['reproduced_epoch29']
    teacher_path = teacher_folder / 'head.pt'
    assert hashlib.sha256(teacher_path.read_bytes()).hexdigest() == '139aee0cdd6dd754500f25952fc6b405dab6a084823ce03013ff1a15b97bd2ea'
    torch.set_num_threads(4)
    teacher = LayerHead()
    teacher.load_state_dict(torch.load(teacher_path, map_location='cpu', weights_only=True), strict=True)
    teacher.eval().requires_grad_(False)
    with torch.no_grad():
        feature_targets = torch.cat([teacher_clip_features(teacher_x[train[i:i + 128]], teacher.layer_logits) for i in range(0, len(train), 128)])
        targets = torch.cat([teacher(teacher_x[train[i:i + 128]]) for i in range(0, len(train), 128)])
    assert targets.shape == (6394, 8) and torch.isfinite(targets).all()
    teacher_correct = targets.argmax(1).eq(labels[train])
    teacher_stats = {'training_tracks': len(train), 'teacher_correct': int(teacher_correct.sum()), 'teacher_wrong': int((~teacher_correct).sum()), 'per_genre': {}, 'mask_training_only': True, 'test_used': False}
    for i, genre in enumerate(GENRES):
        rows = labels[train].eq(i)
        teacher_stats['per_genre'][genre] = {'total': int(rows.sum()), 'correct': int(teacher_correct[rows].sum())}
    (out / 'teacher_training_errors.json').write_text(json.dumps(teacher_stats, indent=2))
    del teacher_x, arrays, teacher
    total = square = count = 0
    for i in range(0, len(train), 64):
        batch = x[train[i:i + 64]].double()
        total += float(batch.sum())
        square += float(batch.square().sum())
        count += batch.numel()
    mean = total / count
    std = max((square / count - mean ** 2) ** 0.5, 1e-06)
    torch.manual_seed(42)
    np.random.seed(42)
    student = student_class(mean, std)
    projector = torch.nn.Linear(2048, 768)
    optimizer = torch.optim.AdamW(list(student.parameters()) + list(projector.parameters()), lr=0.001, weight_decay=0.001)
    weights = sampling_weights(frame.iloc[train])
    history = []
    best = (-1, -1.0)
    state = None
    best_epoch = 0
    start = time.perf_counter()
    config = dict(seed=42, max_epochs=50, patience=8, batch_size=64, temperature=4, hard_weight=0.5, soft_weight=0.5, label_smoothing=0.05, optimizer='AdamW', lr=0.001, weight_decay=0.001, teacher_epoch=30, teacher_sha256=hashlib.sha256(teacher_path.read_bytes()).hexdigest(), teacher_frozen=True, teacher_target_split='training_only', normalization_split='training_only', selection='maximum top400 correct, ties by macro-F1', threshold_rule='original proposal: maximum whole-tie validation coverage with empirical accuracy>=80%, min40; Wilson reported separately', test_used=False)
    config.update(feature_weight=1.0, feature_loss='mean per-clip 1-cosine similarity', feature_target='teacher layer_norm then frozen learned layer mixture, L2 direction', projection='training-only Linear2048to768', feature_target_split='training_only', output_kd='original unmasked0.5CE+0.5T^2KL', initialization='seed42 random residual student; projector created after student, one run', training_only_projection_parameters=sum(p.numel() for p in projector.parameters()))
    if labelaware:
        config['only_loss_change'] = 'Teacher-wrong training rows: hard CE only, weight1; teacher-correct rows: original0.5CE+0.5T^2KL'
    (out / 'fit_started.json').write_text(json.dumps(config, indent=2))
    from sklearn.metrics import f1_score

    def predict():
        student.eval()
        with torch.inference_mode():
            return torch.cat([student(x[valid[i:i + 64]]).softmax(1) for i in range(0, len(valid), 64)]).numpy()
    for epoch in range(1, 51):
        student.train()
        projector.train()
        draw = torch.multinomial(weights, len(train), replacement=True).numpy()
        loss_sum = 0.0
        hard_sum = 0.0
        soft_sum = 0.0
        feature_sum = 0.0
        for i in range(0, len(draw), 64):
            local = draw[i:i + 64]
            idx = train[local]
            optimizer.zero_grad(set_to_none=True)
            student_logits, clip_features = forward_with_features(student, x[idx])
            representation_loss = feature_loss(projector(clip_features), feature_targets[local])
            loss = loss_function(student_logits, targets[local], labels[idx]) + representation_loss
            feature_sum += float(representation_loss.detach()) * len(idx)
            with torch.no_grad():
                hard = torch.nn.functional.cross_entropy(student_logits, labels[idx], label_smoothing=0.05, reduction='none')
                soft = torch.nn.functional.kl_div(torch.log_softmax(student_logits / 4.0, 1), torch.softmax(targets[local] / 4.0, 1), reduction='none').sum(1) * 16.0
                reliable = teacher_correct[local] if labelaware else torch.ones(len(local), dtype=torch.bool)
                hard_sum += float(torch.where(reliable, 0.5 * hard, hard).sum())
                soft_sum += float(torch.where(reliable, 0.5 * soft, torch.zeros_like(soft)).sum())
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite KD loss; stop')
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(idx)
        p = predict()
        y = labels[valid].numpy()
        order = np.argsort(-p.max(1), kind='stable')
        top = order[:400]
        whole_tie = bool(p.max(1)[order[399]] != p.max(1)[order[400]])
        correct = int((p.argmax(1)[top] == y[top]).sum())
        f1 = float(f1_score(y, p.argmax(1), labels=np.arange(8), average='macro', zero_division=0))
        key = (correct if whole_tie else -1, f1)
        history.append(dict(epoch=epoch, train_loss=loss_sum / len(train), hard_contribution=hard_sum / len(train), soft_contribution=soft_sum / len(train), feature_contribution=feature_sum / len(train), validation_accuracy=float((p.argmax(1) == y).mean()), validation_macro_f1=f1, top400_correct=correct, whole_tie_boundary=whole_tie))
        (out / 'history.json').write_text(json.dumps(history, indent=2))
        print(json.dumps(history[-1]), flush=True)
        if key > best:
            best = key
            best_epoch = epoch
            state = copy.deepcopy(student.state_dict())
            torch.save(state, out / 'weights.pt')
            torch.save(copy.deepcopy(projector.state_dict()), out / 'training_projection.pt')
        if epoch - best_epoch >= 8:
            break
    student.load_state_dict(state)
    p = predict()
    y = labels[valid].numpy()
    cutoff = threshold_for_goal(p, y)
    result = metrics(p, y, cutoff)
    mask = p.max(1) >= cutoff
    k = int((p.argmax(1)[mask] == y[mask]).sum())
    order = np.argsort(-p.max(1), kind='stable')
    top = order[:400]
    result.update(threshold=cutoff, accepted_correct=k, wilson_95_lower=float(wilson_lower(k, int(mask.sum()))) if mask.any() else None, best_epoch=best_epoch, epochs=len(history), training_seconds=time.perf_counter() - start, test_used=False, top400={'correct': int((p.argmax(1)[top] == y[top]).sum()), 'total': 400, 'accuracy': float((p.argmax(1)[top] == y[top]).mean()), 'whole_tie_boundary': bool(p.max(1)[order[399]] != p.max(1)[order[400]])})
    with torch.inference_mode():
        train_pred = torch.cat([student(x[train[i:i + 64]]).argmax(1) for i in range(0, len(train), 64)])
    result['training_accuracy'] = float(train_pred.eq(labels[train]).float().mean())
    result['training_teacher_agreement'] = float(train_pred.eq(targets.argmax(1)).float().mean())
    result['training_per_genre_accuracy'] = {g: float(train_pred[labels[train].eq(i)].eq(i).float().mean()) for i, g in enumerate(GENRES)}
    np.save(out / 'validation_probabilities.npy', p)
    val = frame.iloc[valid][['track_id', 'artist_id', 'split', 'genre']].copy()
    val['predicted_genre'] = [GENRES[i] for i in p.argmax(1)]
    val['confidence'] = p.max(1)
    val['correct'] = p.argmax(1) == y
    val['accepted'] = mask
    val.to_csv(out / 'validation_predictions.csv', index=False)
    val.iloc[top].to_csv(out / 'top400_predictions.csv', index=False)
    student.eval()
    torch.jit.trace(student, torch.zeros(1, 3, 1, 64, 216)).save(str(out / 'model.pt'))
    result['model_file_bytes'] = (out / 'model.pt').stat().st_size
    (out / 'config.json').write_text(json.dumps({'genres': GENRES, 'threshold': cutoff, 'positions': [0.1, 0.5, 0.9], 'sample_rate': 22050, 'n_mels': 64, 'frames': 216, 'threads': 4, 'teacher_required_at_inference': False, 'training_projection_required_at_inference': False}, indent=2))
    (out / 'validation_metrics.json').write_text(json.dumps(result, indent=2))
    (out / 'complete.json').write_text(json.dumps({'status': 'complete', 'config': config, 'test_used': False, 'baseline_teacher_overwritten': False, 'method': 'per_clip_feature_distillation'}, indent=2))
    print(json.dumps(result, indent=2), flush=True)

def run(variant):
    folder = VARIANTS[variant][0]
    output = ROOT / 'results' / folder
    started_before = (output / 'fit_started.json').exists()
    try:
        return _run(variant)
    except BaseException as error:
        if not started_before and not (output / 'complete.json').exists():
            output.mkdir(exist_ok=True)
            (output / 'failure.json').write_text(json.dumps({'error':str(error),'automatic_retry':False},indent=2))
        raise


def main():
    run('features')
if __name__ == '__main__':
    main()
