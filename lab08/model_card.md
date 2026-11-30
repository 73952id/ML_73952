# Quantized Fashion-MNIST CNN model card

## Sources and variants

Lab 07 supplies the original teacher (1,018,858 parameters), physically filter-pruned model (767,450 parameters) and distilled student (103,018 parameters). Lab 08 preserves these weights as FP32 references and creates dynamic/static quantized variants. File hashes identify the source checkpoints. No additional training is performed.

Dynamic quantization changes the teacher's two Linear modules to dynamic INT8 operators, leaving convolutions FP32. Static FX quantization uses the default fbgemm qconfig and 500 random training images to calibrate activation observers; convolution and Linear operators are quantized. The same calibration set is used for teacher, pruned and distilled static variants.

Manual 8/4/2-bit symmetric quantization of the teacher's first convolution weight tensor is a separate numerical exercise. The 4/2-bit values are stored in int8 containers and are not deployment models.

## Evaluation and export

Every deployed PyTorch variant is traced, saved and reloaded as TorchScript before evaluation and timing. This makes the serialized-size comparison consistent. Accuracy uses the official 10,000-image test set. Three shuffled timing rounds measure batch-1 and batch-128 inference on prepared CPU inputs with two threads.

The original FP32 teacher is exported to ONNX opset 17 with a dynamic batch dimension. onnx.checker validates the graph. ONNX Runtime CPU outputs are checked against original PyTorch outputs across the entire test set and batch sizes 1, 17 and 257, with maximum absolute tolerance 1e-4.

## Deployment limits

Actual measurements use an Intel CPU and fbgemm, not Apple Silicon, ARM, mobile hardware or a microcontroller. Mobile choices require a compatible backend and device testing. TorchScript/ONNX files are not directly deployable to TinyML microcontrollers; operator support, runtime, RAM and flash must be checked separately. Model-file bytes do not represent runtime memory. Calibration and quantization may change accuracy; a small gain on this test set does not prove a general improvement.

See report.md and results/variants.csv for measured comparisons and proposed platform choices.
