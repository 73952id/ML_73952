"""Lab 11 project hardening on authorized local audio; no downloads."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import wiener
from .audio import ROOT,load_segment,spectrogram
from .predict import Predictor

OUT=ROOT/'results/hardening'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42);torch.set_num_threads(2)
    predictor=Predictor();genres=predictor.config['genres']
    frame=pd.read_csv(ROOT/'results/manifest.csv')
    frame=frame.loc[frame.path.map(lambda p:(ROOT/p).exists())]
    # Reference loudness uses training audio only.
    rms=[]
    for row in frame.loc[frame.split=='training'].itertuples():
        z=load_segment(ROOT/row.path);rms.append(float(z.square().mean().sqrt()))
    reference=float(np.median(rms))
    conditions=['clean','quiet','noise','dropout']
    rows=[]
    for split in ['validation','test']:
        for row in frame.loc[frame.split==split].itertuples():
            signals=[load_segment(ROOT/row.path,p) for p in [.1,.5,.9]]
            for condition in conditions:
                corrupted=[]
                generator=torch.Generator().manual_seed(int(row.track_id))
                for signal in signals:
                    x=signal.clone()
                    if condition=='quiet':x*=.1
                    elif condition=='noise':
                        x=(x+.1*torch.randn(x.shape,generator=generator)).clamp(-1,1)
                    elif condition=='dropout':x[len(x)//3:len(x)//2]=0
                    corrupted.append(x)
                # The validation phase evaluates all fixed candidate mitigations.
                # Test is evaluated only after selection is saved below.
                strategies=['none','rms','wiener'] if split=='validation' else ['none',chosen]
                for strategy in dict.fromkeys(strategies):
                    features=[]
                    for x in corrupted:
                        if strategy=='rms':
                            x=(x*min(10.,reference/max(float(x.square().mean().sqrt()),1e-6))).clamp(-1,1)
                        elif strategy=='wiener':
                            x=torch.from_numpy(np.nan_to_num(wiener(x.numpy(),mysize=7)).astype('float32'))
                        features.append(spectrogram(x))
                    with torch.inference_mode():
                        probs=predictor.model(torch.stack(features)).softmax(1).mean(0)
                    rows.append(dict(split=split,track_id=row.track_id,genre=row.genre,
                                     condition=condition,strategy=strategy,
                                     predicted=genres[int(probs.argmax())],confidence=float(probs.max()),
                                     correct=genres[int(probs.argmax())]==row.genre))
        if split=='validation':
            val=pd.DataFrame(rows);baseline=val.query("strategy=='none'").groupby('condition').correct.mean()
            worst=baseline.drop('clean').idxmin()
            scores=val.query('condition==@worst').groupby('strategy').correct.mean()
            clean=val.query("condition=='clean'").groupby('strategy').correct.mean()
            eligible=[s for s in scores.index if clean[s]>=clean['none']-.025]
            chosen=max(eligible,key=lambda s:(scores[s],s=='none'))
            selection=dict(worst_validation_condition=worst,chosen_strategy=chosen,
                           reference_training_rms=reference,validation_scores=scores.to_dict(),
                           validation_clean=clean.to_dict(),test_used_for_selection=False,
                           frozen_utc=pd.Timestamp.now(tz='UTC').isoformat(),
                           scope='80 local pilot validation and 80 pilot test tracks; previously inspected, not a fresh holdout')
            (OUT/'selection.json').write_text(json.dumps(selection,indent=2))
            print(selection,flush=True)
    results=pd.DataFrame(rows);results.to_csv(OUT/'predictions.csv',index=False)
    results.groupby(['split','strategy','condition']).correct.agg(['mean','count']).to_csv(OUT/'corruption_accuracy.csv')
    results.groupby(['split','strategy','condition','genre']).correct.agg(['mean','count']).to_csv(OUT/'error_slices.csv')
    print('Project hardening complete',flush=True)


if __name__=='__main__':main()
