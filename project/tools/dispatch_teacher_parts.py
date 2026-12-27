"""Publish ready input receipts and dispatch each authorized train/val part once."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent))
from project.src.teacher_shards import manifest_identity, validate_catalog


def main():
    import pandas as pd
    import requests
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--publish-worktree',type=Path,required=True)
    args = parser.parse_args()
    worktree = args.publish_worktree.resolve()
    if not (worktree/'.git').is_file():
        raise ValueError('Expected the isolated project publication worktree')
    state_path = ROOT/'data/mert_cloud_transfer/state.json'
    receipt_path = ROOT/'data/mert_cloud_transfer/dispatch.json'
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {'dispatched':{}}
    frame = pd.read_csv(ROOT/'manifest.csv')
    identity = manifest_identity(frame)
    definitions = []
    for split in ['training','validation']:
        ids = sorted(frame.loc[frame.split==split,'track_id'].astype(int))
        for start in range(0,len(ids),600):
            subset = ids[start:start+600]
            definitions.append({'id':f'{split}-{start//600:03d}','split':split,'track_ids':subset,
                                'members':[f'fma_small/{i//1000:03d}/{i:06d}.mp3' for i in subset]})
    credential = subprocess.run(['git','credential','fill'],input='protocol=https\nhost=github.com\n\n',text=True,capture_output=True,check=True)
    values = dict(line.split('=',1) for line in credential.stdout.splitlines() if '=' in line)
    session = requests.Session()
    session.headers.update(Authorization='Bearer '+values['password'],Accept='application/vnd.github+json')
    base = 'https://api.github.com/repos/73952id/ML_73952'
    branch = 'codex/mert-runner-preflight'
    def git(*args):
        return subprocess.run(['git',*args],cwd=worktree,check=True,text=True,capture_output=True).stdout.strip()
    def save_receipt():
        temporary = receipt_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(receipt,indent=2));os.replace(temporary,receipt_path)
    while True:
        state = json.loads(state_path.read_text())
        assert state['manifest_identity_sha256']==identity
        ready = {p['id']:p for p in state['parts']}
        pending = [p['id'] for p in definitions if p['id'] in ready and p['id'] not in receipt['dispatched']]
        progress = ROOT/'data/mert_cloud_transfer/progress.json'
        complete = progress.exists() and json.loads(progress.read_text()).get('phase')=='complete'
        if pending or (complete and not receipt.get('full_transfer_recorded')):
            catalog = {'version':1,'manifest_identity_sha256':identity,
                       'source_archive_sha1':state['source_archive_sha1'],'source_archive_bytes':state['source_archive_bytes'],
                       'release_url':state['release']['html_url'],
                       'model_sha256':json.loads((ROOT/'results/teacher/preflight_provenance.json').read_text())['files_sha256'],
                       'parts':[ready.get(p['id'],p) for p in definitions]+[p for p in state['parts'] if p['split'] not in ['training','validation']],
                       'extract_ids':[p['id'] for p in definitions], 'test_extraction_allowed':False,
                       'classifier_training_started':False, 'full_transfer_complete':bool(complete)}
            validate_catalog(catalog,frame)
            local = ROOT/'teacher_inputs/catalog.json'
            local.parent.mkdir(exist_ok=True)
            local.write_text(json.dumps(catalog,indent=2))
            destination = worktree/'project/teacher_inputs/catalog.json'
            destination.parent.mkdir(exist_ok=True)
            shutil.copyfile(local,destination)
            git('add','--','project/teacher_inputs/catalog.json')
            if git('diff','--cached','--name-only'):
                git('commit','-m','Record ready encrypted MERT input parts [skip ci]')
                git('push','origin',branch)
            for shard in pending:
                # Dispatch accepted is recorded immediately; do not silently repeat extraction.
                response = session.post(base+'/actions/workflows/project-full.yml/dispatches',
                    json={'ref':branch,'inputs':{'input_kind':'extract','shard':shard}},timeout=60)
                if response.status_code!=204:
                    raise RuntimeError('Dispatch failed HTTP '+str(response.status_code))
                receipt['dispatched'][shard]={'commit':git('rev-parse','HEAD'),'dispatch_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
                save_receipt()
                print('DISPATCHED',shard,flush=True)
            if complete:
                receipt['full_transfer_recorded']=True;save_receipt()
        if complete and len(receipt['dispatched'])==len(definitions):
            print('ALL 13 TRAIN/VALIDATION PARTS DISPATCHED; no test extraction or classifier fit',flush=True)
            return
        time.sleep(20)


if __name__=='__main__':main()
