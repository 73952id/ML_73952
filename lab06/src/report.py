"""Build the Lab 06 report and notebook from completed measured studies."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'


def table(frame, columns):
    frame = frame[columns]
    lines = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---']*len(columns)) + ' |']
    for row in frame.itertuples(index=False, name=None):
        lines.append('| ' + ' | '.join(f'{v:.6g}' if isinstance(v, float) else str(v) for v in row) + ' |')
    return '\n'.join(lines)


def main():
    baseline = json.loads((OUT/'runs/baseline/metrics.json').read_text())
    profile = pd.read_csv(OUT/'profile_breakdown.csv')
    workers = pd.read_csv(OUT/'workers.csv')
    batches = pd.read_csv(OUT/'batch_sizes.csv')
    schedules = pd.read_csv(OUT/'optimizers_schedulers.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, optimizer in zip(axes, ['sgd', 'adam']):
        for scheduler in ['step', 'cosine', 'plateau']:
            history = pd.read_csv(OUT/f'runs/{optimizer}_{scheduler}/history.csv')
            ax.plot(history.epoch, history.lr, 'o-', label=scheduler)
        ax.set(title=optimizer, xlabel='Epoch', ylabel='Learning rate')
        ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT/'learning_rates.png'); plt.close(fig)
    accumulation = json.loads((OUT/'accumulation_check.json').read_text())
    resume = json.loads((OUT/'resume_check.json').read_text())
    text = f'''# Lab 06: Training pipeline

Mariia Liutenko, 73952

## 1. Configuration, model and MLflow

The model is the prescribed CNN from Lab 03, which had the best test accuracy in that lab. Its source is imported read-only. Full Fashion-MNIST uses 55,000 training, 5,000 validation and 10,000 official test images, seed 42, normalization mean 0.2860/std 0.3530. No quick-run limits apply to these studies. The previous 1,024-image demonstration remains historical evidence only.

`config.yaml` is the canonical configuration object. Study overrides are saved in results/configs before each run. Each training process logs parameters, epoch metrics and artifacts to MLflow, saves a complete checkpoint, and records its run ID. The five-epoch baseline test accuracy is {baseline['test_accuracy']:.2%}. Four CPU threads are used, except each loader worker uses one. Test scores are reported for the prescribed comparisons, not used to select checkpoints or tune schedules.

## 2. One-epoch profiling

{table(profile, ['stage','profiler_share_percent','wall_seconds'])}

These are inclusive CPU times in four named scopes, normalized to their sum, not a whole-machine CPU breakdown. The data-loading scope includes iterator/worker startup. The trace is saved compressed under results/runs/profile and logged to MLflow. Profiling adds overhead, so this run is separate from throughput studies.

## 3. Loader workers

{table(workers, ['num_workers','mean_throughput','peak_rss_bytes','data_loading_share'])}

The best observed throughput uses {int(workers.loc[workers.mean_throughput.idxmax(),'num_workers'])} workers. The largest profiled scope is {profile.loc[profile.profiler_share_percent.idxmax(),'stage']}; forward/backward computation dominates the profile. Input tensors are precomputed in RAM, so this tests indexing, collation, IPC and worker startup rather than disk decoding or augmentation. Extra workers do not remove the main model-compute bottleneck and Windows spawn can add overhead. These are one-epoch observations, not repeated system benchmarks.

## 4. Batch-size study

{table(batches, ['batch_size','epochs_completed','mean_throughput','peak_rss_bytes','test_accuracy'])}

Every configuration trains five epochs on the full training split. The highest observed mean throughput is at batch {int(batches.loc[batches.mean_throughput.idxmax(),'batch_size'])}; the largest batch is not automatically fastest. Throughput is the arithmetic mean of per-epoch sample rates and includes the training iterator and optimizer, excluding validation, checkpoint serialization and MLflow. Memory is process RSS sampled every 50 ms, plus worker-reported high-water snapshots where applicable. It includes runtime and data, may count shared pages more than once, and can miss brief peaks. Bytes are reported directly; these are not isolated tensor allocations.

## 5. Optimizers and schedules

{table(schedules, ['optimizer','scheduler','epochs_completed','test_accuracy','train_seconds'])}

All six combinations have equal ten-epoch budgets. SGD uses momentum 0.9 and learning rate 0.05; Adam uses 0.001. StepLR has step size 3/gamma 0.5; CosineAnnealingLR spans ten epochs with eta_min 0.00001; ReduceLROnPlateau monitors validation loss, patience 1/factor 0.5. Learning rates and validation histories are recorded per epoch. Equal epochs do not imply equal execution time. Single-seed differences do not establish general superiority.

## 6. Gradient accumulation

Batch 64 with accumulation 4 emulates batch 256. The last partial group is weighted by its actual sample count. Both configurations use the same initialization, shuffled examples, SGD settings and three-epoch budget. The maximum training-loss difference is {accumulation['max_train_loss_difference']:.6g}; maximum validation-accuracy difference is {accumulation['max_val_accuracy_difference']:.6g}; final test-accuracy difference is {accumulation['test_accuracy_difference']:.6g}. Checks also compare direct and accumulated gradients for full and short groups. Small floating-point differences are expected. The CNN contains no batch normalization or dropout that would otherwise change microbatch behavior.

## 7. Checkpoint interruption and resume

An independent process stops after epoch 3 and saves an epoch-3 checkpoint; a new process resumes to epoch 5. An uninterrupted five-epoch reference uses the same StepLR settings. Checkpoints include model, optimizer, scheduler, history, MLflow run ID, Python/NumPy/Torch RNG states and DataLoader generator state. Maximum parameter difference: {resume['max_parameter_error']:.6g}; maximum loss/accuracy/LR curve difference: {resume['max_curve_error']:.6g}. The same MLflow run is continued: {resume['same_mlflow_run_id']}. This is a controlled process interruption, not a simulated power failure during a file write. Wall-clock timings are not expected to match.

## 8. Individual proposal

See project_proposal.md for the local music-genre tool, FMA-small, success metrics, CPU latency <=50 ms, model size <=5 MB, planned INT8 optimization, name and ID. Instructor approval is external and is not claimed here.

## Evidence and reproduction

README.md lists commands. training_pipeline.ipynb contains executed outputs, tables and plots. MLflow run records are in results/mlruns; each saved run also has a portable config, history, metrics and checkpoint outside the tracking store. MLflow file-store metadata can contain machine-specific absolute paths; use those portable files or regenerate runs on a different checkout. Timing/memory values describe this laptop under its current background load. No other laboratory code or results were changed.
'''
    (ROOT/'report.md').write_text(text, encoding='utf-8')
    old_scope = '**Current scope:** only the short 1,024/256/256 demonstration has been run. Full-data study settings below describe the optional implementation, not completed measurements.'
    for name in ['data_card.md', 'model_card.md']:
        path = ROOT/name
        content = path.read_text(encoding='utf-8').replace(old_scope,
            '**Current scope:** complete full-data studies on 55,000 training, 5,000 validation and 10,000 test images. The old quick demonstration is retained only as historical evidence.')
        if name == 'model_card.md':
            content = content.split('\n## Recorded full-data results')[0]
            content += f'\n## Recorded full-data results\n\nFive-epoch baseline test accuracy: {baseline["test_accuracy"]:.2%}. Exact study results and limitations are in report.md. Full per-run records and MLflow IDs are saved in results/runs; no test-based checkpoint selection is performed.\n'
        path.write_text(content, encoding='utf-8')
    cells=[]
    def md(s): cells.append(dict(cell_type='markdown', metadata={}, source=s.splitlines(keepends=True)))
    def code(s): cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.splitlines(keepends=True)))
    md('# Lab 06: Training pipeline\nMariia Liutenko, 73952\n\nFull measured studies. These cells read saved evidence; they do not start training. To reproduce all runs, use src/run_studies.py.\n')
    code("from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Image\nROOT = Path.cwd() if Path('training_pipeline.ipynb').exists() else Path.cwd()/'lab06'\nOUT = ROOT/'results'\n")
    md('## 1. YAML training, checkpoints and MLflow\nFull training uses 55,000 images. Parameters, metrics and artifacts are logged for each run.\n')
    code("print((ROOT/'config.yaml').read_text())\nprint((OUT/'runs/baseline/metrics.json').read_text())\ndisplay(pd.read_csv(OUT/'runs/baseline/history.csv'))\n")
    for title, files, plots in [
        ('2. One-epoch torch.profiler',['profile_breakdown.csv'],['profile_breakdown.png']),
        ('3. DataLoader worker study',['workers.csv'],['workers.png']),
        ('4. Five-epoch batch-size study',['batch_sizes.csv'],['batch_sizes.png']),
        ('5. Ten-epoch optimizer and scheduler comparisons',['optimizers_schedulers.csv'],['schedulers.png','learning_rates.png']),
        ('6. Gradient accumulation',['accumulation_gradient_check.csv','accumulation.csv'],['accumulation.png']),
        ('7. Interrupt at epoch 3 and resume',[],['resume.png'])]:
        md('## '+title+'\n')
        source=''.join(f"display(pd.read_csv(OUT/{name!r}))\n" for name in files)
        if title.startswith('6.'): source+="print((OUT/'accumulation_check.json').read_text())\n"
        if title.startswith('7.'): source+="print((OUT/'runs/resume_interrupted/interrupted_metrics.json').read_text())\nprint((OUT/'resume_check.json').read_text())\n"
        source+=''.join(f"display(Image(filename=str(OUT/{name!r})))\n" for name in plots)
        code(source)
    md('## 8. Individual project proposal\n')
    code("print((ROOT/'project_proposal.md').read_text())\n")
    md('## Conclusions and measurement limitations\n')
    code("print((ROOT/'report.md').read_text())\n")
    for index, cell in enumerate(cells):
        cell['id'] = f'lab06-{index}'
    nb=dict(cells=cells,metadata={'kernelspec':{'display_name':'Python (course environment)','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11.8'}},nbformat=4,nbformat_minor=5)
    (ROOT/'training_pipeline.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf-8')


if __name__=='__main__': main()
