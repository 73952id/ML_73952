"""Disk-backed full-data log-mel cache; can run alongside audio downloads."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .audio import ROOT, prepare


def paths():
    manifest = ROOT/'results/manifest_full.csv'
    fingerprint = hashlib.sha256(manifest.read_bytes() + (ROOT/'src/audio.py').read_bytes()).hexdigest()
    prefix = ROOT/'data'/('full_features_'+fingerprint[:12])
    return manifest, prefix, fingerprint


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait-for-download',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    out = ROOT/'results/single_segment'
    out.mkdir(parents=True, exist_ok=True)
    manifest,prefix,fingerprint=paths()
    frame=pd.read_csv(manifest)
    feature_path=Path(str(prefix)+'.npy');status_path=Path(str(prefix)+'_status.npy')
    shape=(len(frame),1,64,216)
    if feature_path.exists():
        features=np.load(feature_path,mmap_mode='r+')
        statuses=np.load(status_path,mmap_mode='r+')
        assert features.shape==shape
    else:
        features=np.lib.format.open_memmap(feature_path,mode='w+',dtype='float32',shape=shape)
        statuses=np.lib.format.open_memmap(status_path,mode='w+',dtype='int8',shape=(len(frame),))
        statuses[:]=0;statuses.flush()
    failures_path=Path(str(prefix)+'_failures.json')
    failures=json.loads(failures_path.read_text()) if failures_path.exists() else {}
    for index,row in enumerate(frame.itertuples()):
        if statuses[index]!=0:continue
        file=ROOT/row.path
        if args.wait_for_download:
            deadline=time.monotonic()+7200
            while not file.exists() and time.monotonic()<deadline:time.sleep(2)
        if not file.exists():raise FileNotFoundError(f'Audio missing: {file}. Continue the downloader first.')
        try:
            feature,_=prepare(file)
            array=feature.numpy()
            if array.shape!=(1,64,216) or not np.isfinite(array).all():
                raise ValueError('Invalid feature tensor')
            features[index]=array;statuses[index]=1
        except (RuntimeError,ValueError,OSError) as error:
            statuses[index]=-1
            failures[str(row.track_id)]=str(error)
            print('Excluded undecodable track',row.track_id,str(error)[:160],flush=True)
        if (index+1)%100==0 or index==len(frame)-1:
            features.flush();statuses.flush()
            failures_path.write_text(json.dumps(failures,indent=2),encoding='utf-8')
            print(f'Cached {int((statuses==1).sum())} valid, {int((statuses==-1).sum())} excluded / {len(frame)}',flush=True)
    features.flush();statuses.flush()
    failures_path.write_text(json.dumps(failures,indent=2),encoding='utf-8')
    assert not (statuses==0).any()
    frame['cache_index']=np.arange(len(frame))
    valid=frame.loc[statuses==1].copy()
    valid.to_csv(out/'manifest.csv',index=False)
    frame.loc[statuses==-1].assign(reason=lambda d:d.track_id.astype(str).map(failures)).to_csv(out/'excluded_tracks.csv',index=False)
    metadata={'fingerprint':fingerprint,'features':str(feature_path.relative_to(ROOT)),
              'status':str(status_path.relative_to(ROOT)),'shape':list(shape),'dtype':'float32',
              'requested_tracks':len(frame),'usable_tracks':len(valid),
              'excluded_tracks':len(frame)-len(valid),'split_sizes':valid.split.value_counts().to_dict(),
              'cache_key':'full manifest bytes and audio preprocessing source SHA256',
              'segment':'middle five seconds, unchanged from pilot'}
    (out/'cache_config.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps(metadata,indent=2),flush=True)


if __name__=='__main__':main()
