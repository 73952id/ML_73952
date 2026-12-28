"""Collect only the owner's encrypted train/validation artifacts, never test audio."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd

from .runner_preflight import ROOT, REVISION
from .teacher_shards import validate_catalog
from .teacher_layer_extract import read_checkpoint


def expected_identity(catalog, part):
    provenance = {
        'revision': REVISION, 'manifest': catalog['manifest_identity_sha256'],
        'input_zip': part['archive_sha256'], 'pooling': 'separate3clips13layers_time_mean_v1',
        'encoder_sha256': hashlib.sha256((ROOT/'src/teacher_layerwise.py').read_bytes().replace(b'\r\n', b'\n')).hexdigest(),
    }
    return hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()


def main():
    import requests
    sys.path.insert(0, str(ROOT/'.runtime/runner_lib'))
    from nacl.secret import SecretBox
    catalog = json.loads((ROOT/'teacher_inputs/catalog.json').read_text())
    manifest = pd.read_csv(ROOT/'manifest.csv')
    parts = validate_catalog(catalog, manifest)
    box = SecretBox(__import__('base64').b64decode(os.environ.pop('PROJECT_MERT_DATA_KEY'))) if 'PROJECT_MERT_DATA_KEY' in os.environ else SecretBox((ROOT/'.runtime/mert_data_key.bin').read_bytes())
    token=os.environ.pop('GITHUB_TOKEN',None)
    if token is None:
        credentials=subprocess.run(['git','credential','fill'],input='protocol=https\nhost=github.com\n\n',text=True,capture_output=True,check=True)
        token=dict(line.split('=',1) for line in credentials.stdout.splitlines() if '=' in line)['password']
    headers={'Authorization':'Bearer '+token,'Accept':'application/vnd.github+json'}
    base = 'https://api.github.com/repos/73952id/ML_73952'
    folder = ROOT/'data/mert_layer_features'
    folder.mkdir(parents=True, exist_ok=True)
    receipts, arrays, track_ids = [], [], []
    for name in catalog['extract_ids']:
        part = parts[name]
        response = requests.get(base+'/actions/artifacts',
            params={'name': 'mert-layer-features-'+name, 'per_page': 30}, headers=headers, timeout=60)
        response.raise_for_status()
        available = [a for a in response.json()['artifacts'] if not a['expired']]
        if not available:
            raise ValueError('Missing unexpired artifact: '+name)
        artifact = available[0]
        run_id = artifact['workflow_run']['id']
        run = requests.get(base+'/actions/runs/'+str(run_id), headers=headers, timeout=60)
        run.raise_for_status()
        if run.json()['conclusion'] != 'success' and str(run_id)!=os.environ.get('GITHUB_RUN_ID'):
            raise ValueError('Extraction run not successful: '+name)
        path = folder/(name+'.zip')
        if not path.exists():
            # Requests drops the authorization header on cross-host redirects.
            response = requests.get(artifact['archive_download_url'], headers=headers, timeout=120)
            response.raise_for_status()
            temporary = path.with_suffix('.tmp')
            temporary.write_bytes(response.content)
            os.replace(temporary, path)
        ids = np.array(part['track_ids'], dtype=np.int64)
        identity = expected_identity(catalog, part)
        with zipfile.ZipFile(path) as archive:
            if set(archive.namelist()) != {'features.enc', 'progress.json'}:
                raise ValueError('Unexpected public artifact contents: '+name)
            report = json.loads(archive.read('progress.json'))
            encrypted = archive.read('features.enc')
        if report['shard'] != name or report['split'] != part['split'] or report['status'] != 'complete':
            raise ValueError('Wrong or incomplete shard report: '+name)
        if report['expected'] != len(ids) or report['completed'] != len(ids) or report['identity'] != identity:
            raise ValueError('Wrong shard counts or provenance: '+name)
        if report['encrypted_sha256'] != hashlib.sha256(encrypted).hexdigest():
            raise ValueError('Encrypted checkpoint digest mismatch: '+name)
        vectors, done = read_checkpoint(box, encrypted, ids, identity)
        if not done.all():
            raise ValueError('Incomplete vectors: '+name)
        arrays.append(vectors)
        track_ids.append(ids)
        receipts.append(dict(shard=name,split=part['split'],tracks=len(ids),
            artifact_id=artifact['id'],github_run_id=run_id,
            run_url=run.json()['html_url'],identity=identity,
            encrypted_sha256=report['encrypted_sha256']))
        print('Verified',name,len(ids),'vectors',flush=True)
    features, ids = np.concatenate(arrays), np.concatenate(track_ids)
    expected = manifest.loc[manifest.split.isin(['training','validation'])].sort_values('track_id')
    order = np.argsort(ids)
    features, ids = features[order], ids[order]
    if not np.array_equal(ids, expected.track_id.to_numpy()) or len(np.unique(ids)) != len(ids):
        raise ValueError('Global coverage/uniqueness mismatch')
    if features.shape != (7194,3,13,768) or not np.isfinite(features).all():
        raise ValueError('Invalid complete feature cache')
    cache = folder/'train_validation.npz'
    temporary = cache.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream,features=features,track_ids=ids,
                            manifest_identity=np.array(catalog['manifest_identity_sha256']))
    os.replace(temporary,cache)
    report = dict(status='complete',training=6394,validation=800,total=7194,dimensions=768,
                  manifest_identity=catalog['manifest_identity_sha256'],parts=receipts,
                  feature_cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
                  feature_array_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
                  test_processed=False,classifier_fitted=False,
                  storage='Encrypted artifacts backed up under ignored project/data; plaintext cache local and ignored')
    (ROOT/'results/teacher/layer_extraction_complete.json').write_text(json.dumps(report,indent=2)+'\n')
    print('ALL TRAIN/VALIDATION VECTORS VERIFIED:',features.shape,flush=True)


if __name__ == '__main__':
    main()
