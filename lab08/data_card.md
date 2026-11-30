# Fashion-MNIST data card

## Source

Fashion-MNIST, Zalando Research (2017): https://github.com/zalandoresearch/fashion-mnist. The source repository distributes the data under the MIT license. The task is ten-class recognition of 28x28 grayscale clothing images.

## Use in Lab 08

No model is retrained. The 55,000/5,000 training/validation partition is reproduced with the same seeded permutation as Lab 07. Exactly 500 unique examples are sampled from the training partition, using seed 42, for static-quantization calibration. Original training row IDs and labels are saved in results/calibration_rows.csv. The sample is not selected by test performance.

All 10,000 official test images evaluate every variant. Images use float32 /255 followed by normalization with mean 0.2860 and standard deviation 0.3530. Test and validation images do not fit activation observers. Calibration samples should reflect typical deployment inputs; a small random subset does not guarantee coverage of all rare activation patterns.

## Limits and storage

The dataset is a low-resolution product-image benchmark and does not establish performance on arbitrary photos or other domains. Small accuracy differences are descriptive, from one fixed split. No personal identifiers are added. Raw images stay in the ignored root data/FashionMNIST directory; results store measurements, calibration IDs and model artifacts.
