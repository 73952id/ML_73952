"""One MN10-to-MERT transfer run with early stopping and no test access."""
import copy
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from .data import ROOT, GENRES, manifest, sampling_weights
from .evaluate import metrics
from .distill_features import kd_loss, threshold_for_goal
from .feature_distillation import teacher_clip_features, feature_loss
from .teacher_layerwise import LayerHead
from .teacher_head import wilson_lower
from .mn10_student import MN10Student, PRETRAINED_SHA256
from .mn10_prepare import sha256

TEACHER_SHA256 = '139aee0cdd6dd754500f25952fc6b405dab6a084823ce03013ff1a15b97bd2ea'


def run():
    out = ROOT / 'results/student_mn10_distillation'
    data = ROOT / 'data/student_mn10_distillation'
    out.mkdir(exist_ok=True)
    if (out / 'fit_started.json').exists():
        raise RuntimeError('One MN10 fit already started; no automatic repeat')
    frame = manifest().query("split in ['training','validation']").sort_values('track_id').reset_index(drop=True)
    train = np.flatnonzero(frame.split.eq('training'))
    valid = np.flatnonzero(frame.split.eq('validation'))
    assert len(train) == 6394 and len(valid) == 800
    prep = json.loads((out / 'prefix_complete.json').read_text())
    assert prep['status'] == 'complete' and prep['test_processed'] is False
    assert prep['pretrained_sha256'] == PRETRAINED_SHA256
    assert sha256(data / 'prefix_maps.npy') == prep['prefix_maps_sha256']
    assert np.array_equal(np.load(data / 'track_ids.npy', allow_pickle=False), frame.track_id)
    maps = np.load(data / 'prefix_maps.npy', mmap_mode='r', allow_pickle=False)
    assert maps.shape == (7194, 3, 160, 2, 16) and maps.dtype == np.float32
    receipt = json.loads((ROOT / 'results/teacher/layer_extraction_complete.json').read_text())
    teacher_cache = ROOT / 'data/mert_layer_features/train_validation.npz'
    assert sha256(teacher_cache) == receipt['feature_cache_sha256']
    with np.load(teacher_cache, allow_pickle=False) as archive:
        assert np.array_equal(archive['track_ids'], frame.track_id)
        # Only training teacher features enter the objective.
        teacher_x = torch.from_numpy(archive['features'][train].copy())
    assert teacher_x.shape == (6394, 3, 13, 768) and torch.isfinite(teacher_x).all()
    teacher_folder = ROOT / '.runtime/distillation_teacher/final_replay'
    teacher_path = teacher_folder / 'head.pt'
    assert sha256(teacher_path) == TEACHER_SHA256
    teacher = LayerHead()
    teacher.load_state_dict(torch.load(teacher_path, map_location='cpu', weights_only=True))
    teacher.eval().requires_grad_(False)
    torch.set_num_threads(4)
    with torch.no_grad():
        targets = torch.cat([teacher(teacher_x[i:i + 128]) for i in range(0, len(train), 128)])
        feature_targets = torch.cat([teacher_clip_features(teacher_x[i:i + 128], teacher.layer_logits) for i in range(0, len(train), 128)])
    del teacher_x, teacher
    labels = torch.tensor([GENRES.index(v) for v in frame.genre])
    torch.manual_seed(42)
    np.random.seed(42)
    student = MN10Student(data / 'pretrained.pt')
    projector = torch.nn.Linear(960, 768)
    optimizer = torch.optim.AdamW([
        {'params': student.tail.parameters(), 'lr': 2e-5},
        {'params': student.head.parameters(), 'lr': 5e-4},
        {'params': projector.parameters(), 'lr': 5e-4}], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25, eta_min=0.)
    weights = sampling_weights(frame.iloc[train])
    config = dict(seed=42, max_epochs=25, patience=5, batch_size=64, threads=4,
        pretrained_sha256=PRETRAINED_SHA256, teacher_sha256=TEACHER_SHA256,
        architecture='MN10 pretrained AudioSet64mel; feature modules0-13 frozen;14-16 trainable; LN960->128->8 head',
        batchnorm_running_statistics='frozen throughout backbone; trainable tail affine parameters',
        objective='0.5 smoothedCE +0.5*T^2*KL +1*cosine feature distance',
        temperature=4, label_smoothing=.05, feature_weight=1.,
        head_dropout=.25, tail_lr=2e-5, head_projection_lr=5e-4, weight_decay=1e-4,
        schedule='cosine25epochs tozero', optimizer='AdamW',
        sample_rate=32000, n_mels=64, frames=500, clips=3, positions=[.1,.5,.9],
        prefix_cache_dtype='float32', teacher_targets='training tracks only; per-clip frozen learned layer mixture',
        sampler='existing genre/artist/track-balanced with replacement',
        selection='top400 correct with whole boundary tie, ties by macro-F1',
        threshold_rule='maximum whole-tie validation coverage at empirical precision>=80%, min40',
        training_only_projection='960->768; excluded from export',
        student_parameters=sum(p.numel() for p in student.parameters()),
        trainable_student_parameters=sum(p.numel() for p in student.parameters() if p.requires_grad),
        test_used=False, pretrained_old_fma_checkpoints_used=False, automatic_retry=False)
    (out / 'fit_started.json').write_text(json.dumps(config, indent=2) + '\n')
    start = time.perf_counter()
    history = []
    best_key = (-1, -1.)
    best_epoch = 0
    state = None

    def batch(indices):
        return torch.from_numpy(np.asarray(maps[indices]).copy())

    def predict(indices):
        student.eval()
        with torch.inference_mode():
            return torch.cat([student.from_maps(batch(indices[i:i + 64]))[0].softmax(1)
                for i in range(0, len(indices), 64)]).numpy()

    for epoch in range(1, 26):
        student.train()
        projector.train()
        draw = torch.multinomial(weights, len(train), replacement=True).numpy()
        sums = np.zeros(3)
        for i in range(0, len(draw), 64):
            local = draw[i:i + 64]
            idx = train[local]
            optimizer.zero_grad(set_to_none=True)
            logits, features = student.from_maps(batch(idx))
            output_loss = kd_loss(logits, targets[local], labels[idx])
            representation_loss = feature_loss(projector(features), feature_targets[local])
            loss = output_loss + representation_loss
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss; stop without changing settings')
            loss.backward()
            optimizer.step()
            sums += np.array([float(loss.detach()), float(output_loss.detach()), float(representation_loss.detach())]) * len(idx)
        probabilities = predict(valid)
        y = labels[valid].numpy()
        order = np.argsort(-probabilities.max(1), kind='stable')
        correct = int((probabilities.argmax(1)[order[:400]] == y[order[:400]]).sum())
        whole = bool(probabilities.max(1)[order[399]] != probabilities.max(1)[order[400]])
        f1 = float(f1_score(y, probabilities.argmax(1), labels=np.arange(8), average='macro', zero_division=0))
        history.append(dict(epoch=epoch, train_loss=float(sums[0] / len(train)), output_kd_contribution=float(sums[1] / len(train)),
            feature_contribution=float(sums[2] / len(train)), validation_accuracy=float((probabilities.argmax(1) == y).mean()),
            validation_macro_f1=f1, top400_correct=correct, whole_tie_boundary=whole,
            learning_rates=[g['lr'] for g in optimizer.param_groups]))
        (out / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
        print(json.dumps(history[-1]), flush=True)
        key = (correct if whole else -1, f1)
        if key > best_key:
            best_key = key
            best_epoch = epoch
            state = copy.deepcopy(student.state_dict())
            torch.save(state, out / 'weights.pt')
            torch.save(copy.deepcopy(projector.state_dict()), out / 'training_projection.pt')
        scheduler.step()
        if epoch - best_epoch >= 5:
            break
    student.load_state_dict(state)
    probabilities = predict(valid)
    y = labels[valid].numpy()
    cutoff = threshold_for_goal(probabilities, y)
    result = metrics(probabilities, y, cutoff)
    accepted = probabilities.max(1) >= cutoff
    k = int((probabilities.argmax(1)[accepted] == y[accepted]).sum())
    order = np.argsort(-probabilities.max(1), kind='stable')
    result.update(threshold=cutoff, accepted_correct=k,
        wilson_95_lower=float(wilson_lower(k, int(accepted.sum()))) if accepted.any() else None,
        best_epoch=best_epoch, epochs=len(history), training_seconds=time.perf_counter() - start,
        top400={'correct': int((probabilities.argmax(1)[order[:400]] == y[order[:400]]).sum()), 'total': 400,
            'accuracy': float((probabilities.argmax(1)[order[:400]] == y[order[:400]]).mean()),
            'whole_tie_boundary': bool(probabilities.max(1)[order[399]] != probabilities.max(1)[order[400]])}, test_used=False)
    train_p = predict(train)
    result['training_accuracy'] = float((train_p.argmax(1) == labels[train].numpy()).mean())
    result['training_teacher_agreement'] = float((train_p.argmax(1) == targets.argmax(1).numpy()).mean())
    np.save(out / 'validation_probabilities.npy', probabilities)
    rows = frame.iloc[valid][['track_id', 'artist_id', 'split', 'genre']].copy()
    rows['predicted_genre'] = [GENRES[g] for g in probabilities.argmax(1)]
    rows['confidence'] = probabilities.max(1)
    rows['correct'] = probabilities.argmax(1) == y
    rows['accepted'] = accepted
    rows.to_csv(out / 'validation_predictions.csv', index=False)
    rows.iloc[order[:400]].to_csv(out / 'top400_predictions.csv', index=False)
    student.eval()
    sample = torch.from_numpy(np.load(data / 'training_example_mel.npy', allow_pickle=False))
    with torch.inference_mode():
        exported = torch.jit.trace(student, sample)
        torch.testing.assert_close(exported(sample), student(sample), atol=1e-5, rtol=1e-4)
        exported.save(str(out / 'model.pt'))
    result['model_file_bytes'] = (out / 'model.pt').stat().st_size
    result['fp32_size_limit_met'] = result['model_file_bytes'] <= 5_000_000
    result['int8_and_final_latency_pending'] = True
    (out / 'config.json').write_text(json.dumps({'genres': GENRES, 'threshold': cutoff, 'positions': [.1,.5,.9],
        'sample_rate': 32000, 'n_mels': 64, 'frames': 500, 'clips': 3, 'threads': 4,
        'preprocessing': 'mn10_audio native EfficientAT64mel', 'teacher_required_at_inference': False,
        'training_projection_required_at_inference': False, 'final_deployment_approved': False}, indent=2) + '\n')
    (out / 'validation_metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    (out / 'complete.json').write_text(json.dumps({'status': 'complete', 'config': config, 'test_used': False,
        'method': 'pretrained_MN10_MERT_feature_distillation', 'previous_models_overwritten': False}, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == '__main__':
    run()
