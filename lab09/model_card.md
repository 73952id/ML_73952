# Model card

The measured inference model is the trained Lab 07 Fashion-MNIST teacher CNN: convolution channels 8 and 16, hidden classifier 1280, 10 outputs, 1,018,858 parameters. The FP32 ONNX artifact is the numerically validated Lab 08 export of the same weights. Neither input artifact is changed.

Measurements run on CPU with eval/inference mode. Runtime comparisons use the same normalized input and matched intra/inter-op thread limits. The CodeCarbon training task initializes a separate instance of the same architecture, seed 42, Adam lr 0.001, batch 512, one full epoch on 55,000 training images. It does not replace the original teacher checkpoint.

Timing is local to this processor/software and includes Python/runtime call overhead within each forward. Hardware scheduling, clock changes, background processes and P/E core differences limit generalization. Published Intel export GFLOPS does not specify precision. CodeCarbon energy/carbon values use modeled power and country-average assumptions; they are not direct electrical measurements. No deployment-performance or carbon advantage is claimed without the recorded comparison evidence.
