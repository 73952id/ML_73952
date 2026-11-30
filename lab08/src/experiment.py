"""Quantization/export of recorded Lab 07 models; no retraining or commits."""
import copy
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from torch import nn
from torch.ao.quantization import QConfigMapping, get_default_qconfig, quantize_dynamic
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
from torchvision.datasets import FashionMNIST

from lab07.src.models import CNN


def symmetric_quantize(weights, bits, per_channel=False):
    """Explicit symmetric quantization; no framework quantization API."""
    qmax = 2**(bits-1)-1
    reduce_dims = tuple(range(1, weights.ndim))
    maximum = weights.abs().amax(dim=reduce_dims, keepdim=True) if per_channel else weights.abs().max()
    scale = torch.where(maximum > 0, maximum/qmax, torch.ones_like(maximum))
    integers = torch.round(weights/scale).clamp(-qmax, qmax).to(torch.int8)
    reconstructed = integers.float()*scale
    return integers, reconstructed, scale


class Experiment:
    def __init__(self, root):
        self.root = Path(root)
        self.out = self.root/'results'
        self.out.mkdir(exist_ok=True)
        (self.out/'models').mkdir(exist_ok=True)
        torch.manual_seed(42)
        torch.set_num_threads(2)
        if 'fbgemm' not in torch.backends.quantized.supported_engines:
            raise RuntimeError('This Intel/AMD CPU experiment requires the fbgemm backend.')
        torch.backends.quantized.engine = 'fbgemm'
        self.models, self.rows = {}, []
        self.source_files = {'baseline':'teacher.pt', 'pruned':'structured_25.pt', 'distilled':'student_distilled.pt'}
        source_hashes = {}
        for name, filename in self.source_files.items():
            path = self.root.parent/'lab07'/'results'/'models'/filename
            source_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            model = CNN(checkpoint['channels'], checkpoint['hidden']).eval()
            model.load_state_dict(checkpoint['state_dict'])
            self.models[name] = model
        raw = FashionMNIST(str(self.root.parent/'data'), train=True, download=True)
        test = FashionMNIST(str(self.root.parent/'data'), train=False, download=True)
        split = torch.randperm(60000, generator=torch.Generator().manual_seed(42))
        train_ids, val_ids = split[:55000], split[55000:]
        selection = torch.randperm(55000, generator=torch.Generator().manual_seed(42))[:500]
        calibration_ids = train_ids[selection]
        assert len(set(calibration_ids.tolist())) == 500
        assert set(calibration_ids.tolist()).isdisjoint(val_ids.tolist())
        def normalize(x):
            return ((x.unsqueeze(1).float()/255-.2860)/.3530).contiguous()
        self.calibration = normalize(raw.data[calibration_ids])
        self.tx, self.ty = normalize(test.data), test.targets
        self.sample = self.tx[:128]
        pd.DataFrame({'original_train_row_id':calibration_ids.numpy(),
                      'label':raw.targets[calibration_ids].numpy()}).to_csv(self.out/'calibration_rows.csv',index=False)
        self.config = dict(seed=42, backend='fbgemm', device='cpu', torch_threads=2,
                           calibration_rows=500, calibration_seed=42, calibration_batch=50,
                           calibration_source='random subset of Lab 07 train partition only',
                           test_rows=10000, preprocessing='float32 /255, mean .2860, std .3530',
                           source_files=self.source_files, source_sha256=source_hashes,
                           dynamic_modules=['Linear'], static_method='FX post-training quantization',
                           static_qconfig=str(get_default_qconfig('fbgemm')),
                           storage='all PyTorch variants: serialized, reloaded TorchScript; ONNX stored separately',
                           latency='3 rounds in shuffled order; batch1 100 runs/20 warmups, batch128 20 runs/5 warmups',
                           onnx_opset=17, onnx_absolute_tolerance=1e-4)
        (self.out/'config.json').write_text(json.dumps(self.config,indent=2),encoding='utf-8')
        versions = dict(python=platform.python_version(), torch=str(torch.__version__),
                        onnx=onnx.__version__, onnxruntime=ort.__version__,
                        cpu=platform.processor(), backend=torch.backends.quantized.engine,
                        supported_engines=torch.backends.quantized.supported_engines,
                        onnx_provider='CPUExecutionProvider', threads=2)
        (self.out/'versions.json').write_text(json.dumps(versions,indent=2),encoding='utf-8')

    def manual(self):
        weights = self.models['baseline'].conv1.weight.detach().clone()
        rows, examples = [], []
        arrays = {'original':weights.numpy()}
        for bits in [8,4,2]:
            for per_channel in [False,True]:
                q, reconstructed, scale = symmetric_quantize(weights,bits,per_channel)
                name = 'per_channel' if per_channel else 'per_tensor'
                rows.append(dict(bits=bits, scaling=name, qmax=2**(bits-1)-1, zero_point=0,
                                 tensor_shape=str(tuple(weights.shape)), elements=weights.numel(),
                                 scale_min=float(scale.min()),scale_max=float(scale.max()),
                                 mse=float((weights-reconstructed).square().mean()),
                                 max_absolute_error=float((weights-reconstructed).abs().max())))
                arrays[f'{name}_{bits}_integers'] = q.numpy()
                arrays[f'{name}_{bits}_reconstructed'] = reconstructed.numpy()
                arrays[f'{name}_{bits}_scale'] = scale.numpy()
                assert q.min() >= -(2**(bits-1)-1) and q.max() <= 2**(bits-1)-1
                if not per_channel:
                    indices = list(range(6))+[int(weights.abs().flatten().argmax())]
                    for i in dict.fromkeys(indices):
                        original = float(weights.flatten()[i])
                        s = float(scale)
                        integer = int(q.flatten()[i])
                        back = float(reconstructed.flatten()[i])
                        examples.append(dict(bits=bits, flat_index=i, original=original, scale=s,
                                             divided_by_scale=original/s, integer=integer,
                                             reconstructed=back, squared_error=(original-back)**2))
        pd.DataFrame(rows).to_csv(self.out/'manual_errors.csv',index=False)
        pd.DataFrame(examples).to_csv(self.out/'manual_examples.csv',index=False)
        np.savez(self.out/'manual_tensors.npz',**arrays)
        return pd.DataFrame(rows), pd.DataFrame(examples)

    @torch.inference_mode()
    def accuracy(self, model):
        correct = 0
        for start in range(0,len(self.tx),128):
            logits = model(self.tx[start:start+128])
            correct += int((logits.argmax(1)==self.ty[start:start+128]).sum())
        return correct/len(self.tx)

    def record(self, name, model, source, method):
        model.eval()
        path = self.out/'models'/f'{name}.pt'
        with torch.inference_mode():
            reference = model(self.sample)
            saved = torch.jit.trace(model,self.sample)
            saved.save(str(path))
            loaded = torch.jit.load(str(path),map_location='cpu').eval()
            error = float((loaded(self.sample)-reference).abs().max())
            assert error < 1e-4
        self.models[name] = loaded
        row = dict(variant=name, source=source, method=method, backend='fbgemm' if 'quant' in method else 'PyTorch CPU',
                   test_accuracy=self.accuracy(loaded), artifact=f'models/{name}.pt',
                   size_bytes=path.stat().st_size, reload_max_error=error,
                   dynamic_scope='Linear only' if method=='dynamic quant' else '',
                   parameters_fp32_source=sum(p.numel() for p in self.models[source].parameters())
                   if name != source else sum(p.numel() for p in model.parameters()))
        self.rows = [r for r in self.rows if r['variant']!=name]+[row]
        pd.DataFrame(self.rows).to_csv(self.out/'variants.csv',index=False)
        print(f'{name}: accuracy={row["test_accuracy"]:.2%}, size={row["size_bytes"]/1e6:.3f} MB',flush=True)
        return row

    def dynamic(self):
        # Keep the float source separately: serialization replaces the inference entry.
        self.float_sources = {k:copy.deepcopy(v) for k,v in self.models.items()}
        self.record('baseline', self.float_sources['baseline'], 'baseline','FP32')
        quantized = quantize_dynamic(copy.deepcopy(self.float_sources['baseline']),{nn.Linear},dtype=torch.qint8)
        modules = [name for name,module in quantized.named_modules()
                   if isinstance(module,torch.ao.nn.quantized.dynamic.Linear)]
        assert modules == ['fc1','fc2']
        (self.out/'dynamic_modules.json').write_text(json.dumps(modules,indent=2),encoding='utf-8')
        self.record('dynamic_quant',quantized,'baseline','dynamic quant')
        return pd.DataFrame(self.rows)

    def static_model(self, source, name):
        mapping = QConfigMapping().set_global(get_default_qconfig('fbgemm'))
        prepared = prepare_fx(copy.deepcopy(self.float_sources[source]).eval(),mapping,(self.sample,))
        with torch.inference_mode():
            for start in range(0,500,50):
                prepared(self.calibration[start:start+50])
        converted = convert_fx(prepared).eval()
        modules = {name:type(module).__module__+'.'+type(module).__name__
                   for name,module in converted.named_modules() if 'quantized' in type(module).__module__}
        assert any('Conv' in value for value in modules.values())
        assert any('Linear' in value for value in modules.values())
        (self.out/f'{name}_graph.txt').write_text(str(converted.graph),encoding='utf-8')
        (self.out/f'{name}_modules.json').write_text(json.dumps(modules,indent=2),encoding='utf-8')
        self.record(name,converted,source,'static quant')

    def static(self):
        self.static_model('baseline','static_quant')
        return pd.DataFrame(self.rows)

    def export_onnx(self):
        path = self.out/'models'/'baseline.onnx'
        original = self.float_sources['baseline']
        torch.onnx.export(original,self.sample,str(path),opset_version=17,
                          input_names=['images'],output_names=['logits'],
                          dynamic_axes={'images':{0:'batch'},'logits':{0:'batch'}},
                          do_constant_folding=True)
        onnx.checker.check_model(onnx.load(str(path)))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        max_error, correct, comparisons = 0., 0, []
        with torch.inference_mode():
            for start in range(0,10000,128):
                x = self.tx[start:start+128]
                expected = original(x).numpy()
                actual = self.session.run(None,{'images':x.numpy()})[0]
                error = float(np.max(np.abs(expected-actual)))
                max_error = max(max_error,error)
                correct += int((actual.argmax(1)==self.ty[start:start+128].numpy()).sum())
                comparisons.append(dict(start=start,batch=len(x),max_absolute_error=error))
            for batch in [1,17,257]:
                x = self.tx[:batch]
                actual = self.session.run(None,{'images':x.numpy()})[0]
                error = float(np.max(np.abs(original(x).numpy()-actual)))
                max_error = max(max_error,error)
                comparisons.append(dict(start=0,batch=batch,max_absolute_error=error))
        assert max_error < 1e-4, max_error
        pd.DataFrame(comparisons).to_csv(self.out/'onnx_validation.csv',index=False)
        self.rows.append(dict(variant='onnx_fp32',source='baseline',method='ONNX FP32',backend='ONNX Runtime CPU',
                              test_accuracy=correct/10000,artifact='models/baseline.onnx',size_bytes=path.stat().st_size,
                              reload_max_error=max_error,parameters_fp32_source=sum(p.numel() for p in original.parameters())))
        pd.DataFrame(self.rows).to_csv(self.out/'variants.csv',index=False)
        return dict(max_absolute_error=max_error,tolerance=1e-4,test_examples=10000,
                    additional_batch_sizes=[1,17,257],onnx_accuracy=correct/10000)

    def combine(self):
        self.record('pruned',self.float_sources['pruned'],'pruned','FP32 physically pruned')
        self.record('distilled',self.float_sources['distilled'],'distilled','FP32 distilled')
        self.static_model('pruned','pruned_quant')
        self.static_model('distilled','distilled_quant')
        self.benchmark()
        self.plot()
        return pd.DataFrame(self.rows)

    @torch.inference_mode()
    def benchmark(self):
        rng = np.random.default_rng(42)
        times = []
        for repeat in range(1,4):
            for name in rng.permutation([r['variant'] for r in self.rows]):
                result = dict(variant=name,repeat=repeat)
                for batch,runs,warmup in [(1,100,20),(128,20,5)]:
                    x = self.tx[:batch]
                    if name == 'onnx_fp32':
                        inputs = {'images':x.numpy()}
                        function = lambda:self.session.run(None,inputs)
                    else:
                        model = self.models[name]
                        function = lambda:model(x)
                    for _ in range(warmup):
                        function()
                    samples = []
                    for _ in range(runs):
                        start = time.perf_counter_ns()
                        function()
                        samples.append((time.perf_counter_ns()-start)/1e6)
                    result[f'batch{batch}_median_ms'] = statistics.median(samples)
                times.append(result)
            print(f'Latency round {repeat}/3 completed.',flush=True)
        table = pd.DataFrame(times)
        table.to_csv(self.out/'latency_repetitions.csv',index=False)
        for row in self.rows:
            subset = table[table.variant==row['variant']]
            for batch in [1,128]:
                row[f'batch{batch}_median_ms'] = float(subset[f'batch{batch}_median_ms'].median())
        pd.DataFrame(self.rows).to_csv(self.out/'variants.csv',index=False)

    def plot(self):
        table = pd.DataFrame(self.rows)
        fig,axes = plt.subplots(1,2,figsize=(12,5.5))
        colors = plt.get_cmap('tab10')
        markers = ['o','s','^','x','D','v','P','*']
        for index,(_,row) in enumerate(table.iterrows()):
            for ax,x in [(axes[0],row.batch1_median_ms),(axes[1],row.size_bytes/1e6)]:
                ax.scatter(x,100*row.test_accuracy,s=65,color=colors(index),marker=markers[index],label=row.variant)
        axes[0].set_xlabel('CPU batch-1 latency (ms)')
        axes[1].set_xlabel('Serialized artifact size (MB)')
        for ax in axes:
            ax.set_ylabel('Test accuracy (%)')
            ax.grid(alpha=.3)
            ax.margins(x=.1,y=.15)
        handles,labels = axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=9)
        fig.tight_layout(rect=(0,.14,1,1))
        fig.savefig(self.out/'accuracy_tradeoffs.png',dpi=180)
        plt.close(fig)
