"""Owner-authorized encrypted full-dataset transfer; no plaintext is published."""
import argparse
import base64
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / '.runtime/runner_lib'))
from project.src.teacher_shards import manifest_identity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('--publish', action='store_true', required=True)
    args = parser.parse_args()
    import pandas as pd
    import requests
    from nacl.secret import SecretBox
    from nacl.public import PublicKey, SealedBox
    folder = ROOT / 'data/mert_cloud_transfer'
    folder.mkdir(exist_ok=True)
    (ROOT / 'teacher_inputs').mkdir(exist_ok=True)
    state_path = folder / 'state.json'
    frame = pd.read_csv(ROOT / 'manifest.csv')
    identity = manifest_identity(frame)
    model_hashes = json.loads((ROOT / 'results/teacher/preflight_provenance.json').read_text())['files_sha256']
    with args.archive.open('rb') as stream:
        source_hash = hashlib.file_digest(stream, 'sha1').hexdigest()
    if source_hash != 'ade154f733639d52e35e32f5593efe5be76c6d70':
        raise ValueError('Original user archive SHA1 mismatch')
    credential = subprocess.run(['git', 'credential', 'fill'], input='protocol=https\nhost=github.com\n\n',
                                text=True, capture_output=True, check=True)
    values = dict(line.split('=', 1) for line in credential.stdout.splitlines() if '=' in line)
    session = requests.Session()
    session.headers.update(Authorization='Bearer '+values['password'], Accept='application/vnd.github+json',
                           **{'X-GitHub-Api-Version':'2022-11-28'})
    base = 'https://api.github.com/repos/73952id/ML_73952'
    def api(method, path, **kwargs):
        response = session.request(method, base+path, timeout=60, **kwargs)
        if not response.ok:
            raise RuntimeError(f'GitHub {method} {path}: HTTP {response.status_code}')
        return response.json() if response.content else None
    def save():
        temporary = state_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2), encoding='utf-8');os.replace(temporary,state_path)
    key_path = ROOT / '.runtime/mert_data_key.bin'
    if state_path.exists():
        state = json.loads(state_path.read_text())
        assert state['manifest_identity_sha256'] == identity and state['source_archive_sha1'] == source_hash
        key = key_path.read_bytes()
    else:
        key = os.urandom(SecretBox.KEY_SIZE);key_path.write_bytes(key)
        release = api('POST', '/releases', json={'tag_name':'project-mert-fma-inputs-v1',
            'name':'Encrypted FMA-small inputs for project MERT extraction',
            'body':'Full user-provided FMA-small repacked without changing file contents into encrypted parts, explicitly authorized by the repository owner. No plaintext audio or key is published.',
            'draft':False,'prerelease':True,'make_latest':'false'})
        state = dict(manifest_identity_sha256=identity,source_archive_sha1=source_hash,
                     source_archive_bytes=args.archive.stat().st_size,release=release,parts=[])
        save()
    public = api('GET','/actions/secrets/public-key')
    sealed = SealedBox(PublicKey(base64.b64decode(public['key']))).encrypt(base64.b64encode(key))
    api('PUT','/actions/secrets/PROJECT_MERT_DATA_KEY',json={'key_id':public['key_id'],'encrypted_value':base64.b64encode(sealed).decode()})
    box = SecretBox(key)
    with zipfile.ZipFile(args.archive) as source:
        audio = {int(Path(i.filename).stem):i.filename for i in source.infolist()
                 if i.filename.endswith('.mp3') and Path(i.filename).stem.isdigit()}
        assert len(audio)==8000 and len(source.namelist())==len(set(source.namelist()))
        definitions = []
        covered = set()
        for split in ['training','validation','test']:
            ids = sorted(frame.loc[frame.split==split,'track_id'].astype(int))
            for start in range(0,len(ids),600):
                subset = ids[start:start+600];names=[audio[i] for i in subset]
                definitions.append({'id':f'{split}-{start//600:03d}','split':split,'track_ids':subset,'members':names})
                covered.update(names)
        excluded = sorted(set(audio)-set(frame.track_id.astype(int)))
        assert len(excluded)==6
        names=[audio[i] for i in excluded];covered.update(names)
        definitions.append({'id':'excluded-000','split':'excluded','track_ids':excluded,'members':names})
        metadata=sorted(set(source.namelist())-covered)
        if metadata:definitions.append({'id':'metadata-000','split':'metadata','track_ids':[],'members':metadata})
        assert sum(len(p['members']) for p in definitions)==len(source.namelist())
        completed={p['id']:p for p in state['parts']}
        for number,part in enumerate(definitions,1):
            if part['id'] in completed:continue
            encrypted_path=folder/(part['id']+'.enc');sidecar=folder/(part['id']+'.json')
            if not sidecar.exists():
                plain_path=folder/(part['id']+'.zip')
                with zipfile.ZipFile(plain_path,'w',compression=zipfile.ZIP_STORED) as target:
                    for name in part['members']:target.writestr(name,source.read(name))
                plain=plain_path.read_bytes();archive_hash=hashlib.sha256(plain).hexdigest()
                encrypted=bytes(box.encrypt(plain));encrypted_path.write_bytes(encrypted)
                part.update(archive_sha256=archive_hash,encrypted_sha256=hashlib.sha256(encrypted).hexdigest(),encrypted_bytes=len(encrypted))
                sidecar.write_text(json.dumps(part,indent=2),encoding='utf-8')
                del plain,encrypted;plain_path.unlink();gc.collect()
            else:part=json.loads(sidecar.read_text())
            print('Uploading',part['id'],number,'/',len(definitions),part['encrypted_bytes'],'encrypted bytes',flush=True)
            upload=state['release']['upload_url'].split('{')[0]
            class ProgressFile:
                def __init__(self,path):self.file=path.open('rb');self.last=0
                def read(self,n=-1):
                    data=self.file.read(n)
                    if time.monotonic()-self.last>5:
                        self.last=time.monotonic()
                        (folder/'progress.json').write_text(json.dumps({'phase':'upload','part':part['id'],'part_number':number,'parts_total':len(definitions),'bytes_read':self.file.tell(),'bytes_total':part['encrypted_bytes']}))
                    return data
                def __getattr__(self,name):return getattr(self.file,name)
            body=ProgressFile(encrypted_path)
            try:
                response=session.post(upload,params={'name':part['id']+'.enc'},data=body,
                    headers={'Content-Type':'application/octet-stream','Content-Length':str(part['encrypted_bytes'])},timeout=(30,300))
            finally:body.file.close()
            if not response.ok:raise RuntimeError('Encrypted upload failed: '+str(response.status_code)+' '+part['id'])
            asset=response.json()
            part.update(asset_id=asset['id'],asset_api_url=asset['url'])
            state['parts'].append(part);save()
            print('Uploaded',part['id'],flush=True)
    catalog={'version':1,'manifest_identity_sha256':identity,'source_archive_sha1':source_hash,
             'source_archive_bytes':state['source_archive_bytes'],'release_url':state['release']['html_url'],
             'model_sha256':model_hashes,'parts':state['parts'],
             'extract_ids':[p['id'] for p in state['parts'] if p['split'] in ['training','validation']],
             'test_extraction_allowed':False,'classifier_training_started':False}
    (ROOT/'teacher_inputs/catalog.json').write_text(json.dumps(catalog,indent=2),encoding='utf-8')
    (folder/'progress.json').write_text(json.dumps({'phase':'complete','parts':len(state['parts']),'extract_parts':len(catalog['extract_ids'])}))
    print('FULL ENCRYPTED TRANSFER COMPLETE',len(state['parts']),'parts;',len(catalog['extract_ids']),'train/validation jobs; test not scheduled',flush=True)


if __name__=='__main__':main()
