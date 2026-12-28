"""One resumable, authenticated input shard; no classifier fitting or test use."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import time
import zipfile

from .teacher_shards import validate_catalog
from .runner_preflight import download, REVISION, ROOT


def checkpoint_bytes(box, features, ids, done, identity):
    import numpy as np
    stream = io.BytesIO()
    np.savez_compressed(stream, features=features, track_ids=ids, done=done,
                        identity=np.array(identity))
    return bytes(box.encrypt(stream.getvalue()))


def read_checkpoint(box, encrypted, ids, identity):
    import numpy as np
    with np.load(io.BytesIO(box.decrypt(encrypted)), allow_pickle=False) as data:
        if str(data['identity']) != identity or not np.array_equal(data['track_ids'], ids):
            raise ValueError('Checkpoint identity mismatch')
        features, done = data['features'].copy(), data['done'].copy()
    if features.shape != (len(ids), 3, 13, 768) or features.dtype != np.float32 or done.shape != (len(ids),) or done.dtype != bool:
        raise ValueError('Checkpoint shape/dtype mismatch')
    if not np.isfinite(features[done]).all():
        raise ValueError('Nonfinite completed vectors')
    return features, done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--shard', required=True)
    args = parser.parse_args()
    import numpy as np
    import pandas as pd
    import requests
    from nacl.secret import SecretBox
    catalog = json.loads((ROOT / 'teacher_inputs/catalog.json').read_text())
    parts = validate_catalog(catalog, pd.read_csv(ROOT / 'manifest.csv'))
    if args.shard not in catalog['extract_ids']:
        raise ValueError('Only declared train/validation parts may be extracted')
    part = parts[args.shard]
    ids = np.array(part['track_ids'], dtype=np.int64)
    folder = ROOT / '.runtime/mert_layer_extract' / args.shard
    public = folder / 'public'
    public.mkdir(parents=True, exist_ok=True)
    token = os.environ.pop('GITHUB_TOKEN')
    box = SecretBox(base64.b64decode(os.environ.pop('PROJECT_MERT_DATA_KEY')))
    identity_spec = {'revision':REVISION, 'manifest':catalog['manifest_identity_sha256'],
                     'input_zip':part['archive_sha256'], 'pooling':'separate3clips13layers_time_mean_v1',
                     'encoder_sha256':hashlib.sha256((ROOT/'src/teacher_layerwise.py').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    identity = hashlib.sha256(json.dumps(identity_spec, sort_keys=True).encode()).hexdigest()
    features = np.zeros((len(ids),3,13,768),dtype=np.float32)
    done = np.zeros(len(ids),dtype=bool)
    # Resume the newest compatible checkpoint from a prior attempt of this part.
    base = 'https://api.github.com/repos/73952id/ML_73952'
    headers = {'Authorization':'Bearer '+token, 'Accept':'application/vnd.github+json'}
    response = requests.get(base+'/actions/artifacts', params={'name':'mert-layer-features-'+args.shard,'per_page':30}, headers=headers,timeout=60)
    response.raise_for_status()
    for artifact in response.json()['artifacts']:
        if artifact['expired']:
            continue
        temporary = folder/'resume.zip'
        try:
            download(artifact['archive_download_url'], temporary, token)
            with zipfile.ZipFile(temporary) as archive:
                features, done = read_checkpoint(box, archive.read('features.enc'), ids, identity)
            print('Resumed',int(done.sum()),'vectors',flush=True)
            break
        except (ValueError, KeyError, zipfile.BadZipFile):
            print('Ignoring incompatible checkpoint',artifact['id'],flush=True)
        finally:
            temporary.unlink(missing_ok=True)
    def save(status):
        encrypted = checkpoint_bytes(box,features,ids,done,identity)
        temporary = public/'features.tmp'
        temporary.write_bytes(encrypted)
        os.replace(temporary,public/'features.enc')
        report = dict(shard=args.shard,split=part['split'],completed=int(done.sum()),expected=len(ids),
                      status=status,identity=identity,provenance=identity_spec,
                      encrypted_sha256=hashlib.sha256(encrypted).hexdigest(),
                      github_run_id=os.environ.get('GITHUB_RUN_ID'),github_sha=os.environ.get('GITHUB_SHA'),
                      classifier_fitted=False,test_processed=False)
        temporary = public/'progress.tmp'
        temporary.write_text(json.dumps(report,indent=2))
        os.replace(temporary,public/'progress.json')
        print(json.dumps({k:report[k] for k in ['shard','completed','expected','status']}),flush=True)
    save('starting')
    encrypted_path, archive_path = folder/'input.enc', folder/'input.zip'
    try:
        if not done.all():
            download(part['asset_api_url'],encrypted_path,token)
            content = encrypted_path.read_bytes()
            if hashlib.sha256(content).hexdigest() != part['encrypted_sha256']:
                raise ValueError('Ciphertext checksum mismatch')
            plain = box.decrypt(content)
            if hashlib.sha256(plain).hexdigest() != part['archive_sha256']:
                raise ValueError('Archive checksum mismatch')
            archive_path.write_bytes(plain)
            del plain,content
            model_folder = ROOT/'data/mert95'
            model_folder.mkdir(parents=True,exist_ok=True)
            for name in catalog['model_sha256']:
                download(f'https://huggingface.co/m-a-p/MERT-v1-95M/resolve/{REVISION}/{name}', model_folder/name)
            del token
            from .teacher_layerwise import LayerEncoder
            encoder = LayerEncoder(model_folder,catalog['model_sha256'])
            with zipfile.ZipFile(archive_path) as archive:
                if sorted(archive.namelist()) != sorted(part['members']):
                    raise ValueError('Shard members mismatch')
                for index,track in enumerate(ids):
                    if done[index]:
                        continue
                    features[index] = encoder.encode_layers(archive.read(f'fma_small/{track//1000:03d}/{track:06d}.mp3'))
                    done[index] = True
                    if done.sum() % 25 == 0:
                        save('extracting')
        save('complete')
    except BaseException:
        save('interrupted')
        raise
    finally:
        archive_path.unlink(missing_ok=True)
        encrypted_path.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
