"""Verify the running local individual-project prototype over real HTTP."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT


def main():
    base = 'http://127.0.0.1:8765'
    page = requests.get(base+'/', timeout=10)
    page.raise_for_status()
    configuration = requests.get(base+'/config', timeout=10)
    configuration.raise_for_status()
    genres = configuration.json()['genres']
    manifest = pd.read_csv(PROJECT/'results/manifest.csv')
    sample = next(row for row in manifest.loc[manifest.split == 'test'].itertuples() if (PROJECT / row.path).exists())
    audio = PROJECT/sample.path
    result = requests.post(base+'/predict?filename='+quote(audio.name), data=audio.read_bytes(),
                           headers={'Content-Type':'application/octet-stream'}, timeout=30)
    result.raise_for_status()
    response = result.json()
    assert response['suggested_genre'] in genres
    assert response['status'] in ['auto_tag','needs_review']
    assert len(response['scores']) == 8 and abs(sum(response['scores'].values())-1)<1e-5
    proof = {'verified_at_utc': datetime.now(timezone.utc).isoformat(), 'deployment':'local CPU prototype',
             'url':base,'page_status':page.status_code,'config_status':configuration.status_code,
             'prediction_status':result.status_code,'sample_track_id':int(sample.track_id),
             'model_sha256':hashlib.sha256((PROJECT/'results/genre_cnn.pt').read_bytes()).hexdigest(),
             'response':response,'reproduce':'python -m project.src.app --port 8765 from repository root',
             'scope':'Local deployment on this computer; requires the server process to remain running.'}
    (ROOT/'results/project_deployment.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
    print(json.dumps(proof,indent=2))


if __name__ == '__main__':
    main()
