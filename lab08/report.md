# Lab 08: Quantization and export

## 1. Manual quantization

I used the first convolution weight tensor from the trained Lab 07 teacher. It has shape 8x1x3x3, or 72 weights. I calculated quantization directly from the formulas, without calling a quantization API:

`scale = max(abs(W)) / Qmax`, `q = clip(round(W / scale), -Qmax, Qmax)`, `W_restored = q * scale`.

The zero-point is 0. Qmax is 127 for 8 bits, 7 for 4 bits and 1 for 2 bits. This keeps the range symmetric, leaving the most negative signed code unused. Two-bit symmetric quantization therefore uses -1, 0 and 1. MSE is the mean of `(W - W_restored)^2` over all 72 weights.

For example, one weight is **0.305277**. At 8 bits the scale is **0.003948068**. Dividing gives **77.323212**, which rounds to **77**. Multiplying back gives **0.304001**, with squared error **1.62837e-06**. More worked values are saved in manual_examples.csv.

| Bits | Scaling | MSE | Maximum absolute error |
|---|---|---:|---:|
| 8 | per tensor | 1.3317144e-06 | 0.0019545555 |
| 8 | per channel | 6.8342933e-07 | 0.0019543618 |
| 4 | per tensor | 0.00039699045 | 0.035090938 |
| 4 | per channel | 0.00024774778 | 0.034880981 |
| 2 | per tensor | 0.025732687 | 0.24587743 |
| 2 | per channel | 0.012876998 | 0.23550493 |

Using fewer bits increased the error. Per-channel scaling used a separate scale for each output filter and gave lower MSE at all three bit widths. Four- and two-bit results are numerical simulations stored in int8 arrays; they are not packed low-bit models or measured low-bit kernels.

## 2. Dynamic quantization

The computer uses an Intel CPU, so I selected **fbgemm**. Dynamic quantization changed the two Linear layers to INT8; convolutions stayed in FP32. This is useful here because most teacher weights are in the fully connected layers.

Accuracy changed from **87.37%** to **87.42%**. The model file decreased from **4.086 MB** to **1.043 MB**. No model was retrained.

## 3. Static quantization

I used FX prepare/convert with the default fbgemm configuration. Calibration used **500 unique random training images**, sampled with seed 42 from the same 55,000-image training partition as Lab 07. They covered all **10 classes**. The original row IDs and labels are saved in calibration_rows.csv. Test and validation images were not used to fit observers.

Calibration estimates the ranges of intermediate activations. If the calibration set contains only a narrow type of input, these ranges may not suit real images: values can be clipped or represented too coarsely. Random samples from the actual training distribution help cover typical inputs, but do not guarantee every rare case.

The converted model contains quantized convolution and Linear operators. It reached **87.33% accuracy**, with a file size of **1.067 MB**. Dynamic and static quantization both kept accuracy close to the original model in this experiment.

## 4. ONNX export

I exported the original FP32 teacher using torch.onnx.export, opset 17 and a dynamic batch dimension. The model passed onnx.checker and ran with ONNX Runtime CPUExecutionProvider.

I compared its logits with original PyTorch outputs on all 10,000 test images, plus batches of 1, 17 and 257. The maximum absolute difference was **5.7220459e-06**, below the required **1e-4**. ONNX test accuracy was **87.37%**.

## 5. Combined models and deployment choices

I also quantized the physically pruned 25% model and the distilled student from Lab 07. The same 500 calibration images were used for all static variants.

Every PyTorch variant was saved and reloaded as TorchScript before evaluation and timing. File sizes include the saved graph and packed weights. They are measured deployment artifacts, not estimates from parameter count, and differ slightly from the raw state-dictionary sizes in Lab 07. ONNX uses its own file format.

All variants used the same 10,000 test images. CPU timings exclude image preparation and file loading. For batch 1, each round used 20 warm-up calls and 100 timed calls; for batch 128, five warm-ups and 20 calls. I ran three rounds with shuffled model order and report the median of round medians. PyTorch and ONNX Runtime both used two intra-op CPU threads; ONNX used one inter-op thread. Timing variation and different runtimes limit how broadly these results can be generalized.

| Variant | Accuracy % | File MB | Batch-1 ms | Batch-128 ms | Backend |
|---|---:|---:|---:|---:|---|
| baseline | 87.37 | 4.086 | 0.80045 | 22.62760 | PyTorch CPU |
| dynamic_quant | 87.42 | 1.043 | 0.45225 | 20.54385 | fbgemm |
| static_quant | 87.33 | 1.067 | 0.49295 | 19.65905 | fbgemm |
| onnx_fp32 | 87.37 | 4.077 | 0.30150 | 9.26645 | ONNX Runtime CPU |
| pruned | 88.14 | 3.081 | 0.58455 | 16.14580 | PyTorch CPU |
| distilled | 85.77 | 0.423 | 0.39245 | 15.39615 | PyTorch CPU |
| pruned_quant | 88.31 | 0.816 | 0.36900 | 18.94275 | fbgemm |
| distilled_quant | 86.20 | 0.130 | 0.33815 | 15.11435 | fbgemm |

![Accuracy versus latency and size](results/accuracy_tradeoffs.png)

Pruning plus static quantization reached **88.31%**, compared with **88.14%** before quantization, and reduced its file to **0.816 MB**. The quantized distilled student was the smallest at **0.130 MB**, with **86.20% accuracy**. Small accuracy gains after quantization are observations on this test set, not proof that lower precision always improves accuracy.

| Platform | My choice | Reason and remaining checks |
|---|---|---|
| Cloud, Intel/AMD CPU | pruned_quant | Highest measured accuracy here, small file and fbgemm support. ONNX FP32 is a tested alternative when that runtime is preferred. |
| Edge, Intel/AMD CPU | pruned_quant | Keeps accuracy close to the pruned model while reducing storage. Measure on the actual edge device before deployment. |
| Mobile | distilled_quant as a candidate | Smallest model, but the fbgemm artifact is not a tested mobile/ARM deployment. Rebuild with a supported device backend, such as qnnpack where available, and remeasure quality, latency and RAM. |
| TinyML | Distilled INT8 architecture as a starting point | No current artifact is ready for a microcontroller. Convert to a supported MCU runtime and check operators, peak RAM and flash. A small .pt file alone does not prove it fits. |

The main result is that INT8 substantially reduced file sizes while retaining accuracy. Dynamic quantization was enough to shrink this FC-heavy teacher. Static quantization also covered the convolutions, and combining it with earlier compression gave smaller deployment models. Actual hardware/backend support still determines what can be deployed.

## Sources

Lab Manual: Labs 08, Quantization and export; assigned Reddi Chapter 10, sections 10.3-10.5 and 10.8. Fashion-MNIST and trained model provenance are described in data_card.md and model_card.md. Results use the pinned local PyTorch and ONNX Runtime versions recorded in results/versions.json.
