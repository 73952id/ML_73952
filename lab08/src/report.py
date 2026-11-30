"""Write a short report from Lab 08 measurements."""
from pathlib import Path
import pandas as pd


def build_report(root):
    root = Path(root)
    out = root/'results'
    variants = pd.read_csv(out/'variants.csv')
    errors = pd.read_csv(out/'manual_errors.csv')
    examples = pd.read_csv(out/'manual_examples.csv')
    validation = pd.read_csv(out/'onnx_validation.csv')
    calibration = pd.read_csv(out/'calibration_rows.csv')
    def get(name):
        return variants.loc[variants.variant==name].iloc[0]
    baseline, dynamic, static = [get(k) for k in ['baseline','dynamic_quant','static_quant']]
    pruned, combined, small = [get(k) for k in ['pruned','pruned_quant','distilled_quant']]
    worked = examples[(examples.bits==8)&(examples.flat_index==0)].iloc[0]
    text = f'''# Lab 08: Quantization and export

## 1. Manual quantization

I used the first convolution weight tensor from the trained Lab 07 teacher. It has shape 8x1x3x3, or 72 weights. I calculated quantization directly from the formulas, without calling a quantization API:

`scale = max(abs(W)) / Qmax`, `q = clip(round(W / scale), -Qmax, Qmax)`, `W_restored = q * scale`.

The zero-point is 0. Qmax is 127 for 8 bits, 7 for 4 bits and 1 for 2 bits. This keeps the range symmetric, leaving the most negative signed code unused. Two-bit symmetric quantization therefore uses -1, 0 and 1. MSE is the mean of `(W - W_restored)^2` over all 72 weights.

For example, one weight is **{worked.original:.6f}**. At 8 bits the scale is **{worked.scale:.9f}**. Dividing gives **{worked.divided_by_scale:.6f}**, which rounds to **{int(worked.integer)}**. Multiplying back gives **{worked.reconstructed:.6f}**, with squared error **{worked.squared_error:.6g}**. More worked values are saved in manual_examples.csv.

| Bits | Scaling | MSE | Maximum absolute error |
|---|---|---:|---:|
'''
    for _,row in errors.iterrows():
        text += f'| {int(row.bits)} | {row.scaling.replace("_"," ")} | {row.mse:.8g} | {row.max_absolute_error:.8g} |\n'
    text += f'''
Using fewer bits increased the error. Per-channel scaling used a separate scale for each output filter and gave lower MSE at all three bit widths. Four- and two-bit results are numerical simulations stored in int8 arrays; they are not packed low-bit models or measured low-bit kernels.

## 2. Dynamic quantization

The computer uses an Intel CPU, so I selected **fbgemm**. Dynamic quantization changed the two Linear layers to INT8; convolutions stayed in FP32. This is useful here because most teacher weights are in the fully connected layers.

Accuracy changed from **{100*baseline.test_accuracy:.2f}%** to **{100*dynamic.test_accuracy:.2f}%**. The model file decreased from **{baseline.size_bytes/1e6:.3f} MB** to **{dynamic.size_bytes/1e6:.3f} MB**. No model was retrained.

## 3. Static quantization

I used FX prepare/convert with the default fbgemm configuration. Calibration used **500 unique random training images**, sampled with seed 42 from the same 55,000-image training partition as Lab 07. They covered all **{calibration.label.nunique()} classes**. The original row IDs and labels are saved in calibration_rows.csv. Test and validation images were not used to fit observers.

Calibration estimates the ranges of intermediate activations. If the calibration set contains only a narrow type of input, these ranges may not suit real images: values can be clipped or represented too coarsely. Random samples from the actual training distribution help cover typical inputs, but do not guarantee every rare case.

The converted model contains quantized convolution and Linear operators. It reached **{100*static.test_accuracy:.2f}% accuracy**, with a file size of **{static.size_bytes/1e6:.3f} MB**. Dynamic and static quantization both kept accuracy close to the original model in this experiment.

## 4. ONNX export

I exported the original FP32 teacher using torch.onnx.export, opset 17 and a dynamic batch dimension. The model passed onnx.checker and ran with ONNX Runtime CPUExecutionProvider.

I compared its logits with original PyTorch outputs on all 10,000 test images, plus batches of 1, 17 and 257. The maximum absolute difference was **{validation.max_absolute_error.max():.8g}**, below the required **1e-4**. ONNX test accuracy was **{100*get('onnx_fp32').test_accuracy:.2f}%**.

## 5. Combined models and deployment choices

I also quantized the physically pruned 25% model and the distilled student from Lab 07. The same 500 calibration images were used for all static variants.

Every PyTorch variant was saved and reloaded as TorchScript before evaluation and timing. File sizes include the saved graph and packed weights. They are measured deployment artifacts, not estimates from parameter count, and differ slightly from the raw state-dictionary sizes in Lab 07. ONNX uses its own file format.

All variants used the same 10,000 test images. CPU timings exclude image preparation and file loading. For batch 1, each round used 20 warm-up calls and 100 timed calls; for batch 128, five warm-ups and 20 calls. I ran three rounds with shuffled model order and report the median of round medians. PyTorch and ONNX Runtime both used two intra-op CPU threads; ONNX used one inter-op thread. Timing variation and different runtimes limit how broadly these results can be generalized.

| Variant | Accuracy % | File MB | Batch-1 ms | Batch-128 ms | Backend |
|---|---:|---:|---:|---:|---|
'''
    for _,row in variants.iterrows():
        text += (f'| {row.variant} | {100*row.test_accuracy:.2f} | {row.size_bytes/1e6:.3f} '
                 f'| {row.batch1_median_ms:.5f} | {row.batch128_median_ms:.5f} | {row.backend} |\n')
    text += f'''
![Accuracy versus latency and size](results/accuracy_tradeoffs.png)

Pruning plus static quantization reached **{100*combined.test_accuracy:.2f}%**, compared with **{100*pruned.test_accuracy:.2f}%** before quantization, and reduced its file to **{combined.size_bytes/1e6:.3f} MB**. The quantized distilled student was the smallest at **{small.size_bytes/1e6:.3f} MB**, with **{100*small.test_accuracy:.2f}% accuracy**. Small accuracy gains after quantization are observations on this test set, not proof that lower precision always improves accuracy.

| Platform | My choice | Reason and remaining checks |
|---|---|---|
| Cloud, Intel/AMD CPU | pruned_quant | Highest measured accuracy here, small file and fbgemm support. ONNX FP32 is a tested alternative when that runtime is preferred. |
| Edge, Intel/AMD CPU | pruned_quant | Keeps accuracy close to the pruned model while reducing storage. Measure on the actual edge device before deployment. |
| Mobile | distilled_quant as a candidate | Smallest model, but the fbgemm artifact is not a tested mobile/ARM deployment. Rebuild with a supported device backend, such as qnnpack where available, and remeasure quality, latency and RAM. |
| TinyML | Distilled INT8 architecture as a starting point | No current artifact is ready for a microcontroller. Convert to a supported MCU runtime and check operators, peak RAM and flash. A small .pt file alone does not prove it fits. |

The main result is that INT8 substantially reduced file sizes while retaining accuracy. Dynamic quantization was enough to shrink this FC-heavy teacher. Static quantization also covered the convolutions, and combining it with earlier compression gave smaller deployment models. Actual hardware/backend support still determines what can be deployed.

## Sources

Lab Manual: Labs 08, Quantization and export; assigned Reddi Chapter 10, sections 10.3-10.5 and 10.8. Fashion-MNIST and trained model provenance are described in data_card.md and model_card.md. Results use the pinned local PyTorch and ONNX Runtime versions recorded in results/versions.json.
'''
    (root/'report.md').write_text(text,encoding='utf-8')


if __name__ == '__main__':
    build_report(Path(__file__).resolve().parents[1])
