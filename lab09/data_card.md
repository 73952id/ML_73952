# Data card

Fashion-MNIST, loaded from the existing root data cache, source: https://github.com/zalandoresearch/fashion-mnist.

Inference inputs are the first 128 images from the official test set, normalized float32 using `/255`, mean 0.2860 and std 0.3530, matching the teacher. Batch-one timing consistently uses the first image, not a new random image for each call. Batch scaling uses prefixes of the same prepared tensor. Latency measures execution from already prepared inputs, not loading or preprocessing.

The CodeCarbon training experiment uses the seed-42 permutation of the official 60,000 training rows, first 55,000, matching Lab 07's training partition. One complete training epoch is measured; validation is outside the experiment. No test data is used for gradient updates. Kernel microbenchmarks use seeded synthetic FP32 matrices and vectors. Model/runtime hashes and exact experimental settings are saved with the results.
