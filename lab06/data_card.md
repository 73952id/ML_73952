# Fashion-MNIST data card

**Current scope:** complete full-data studies on 55,000 training, 5,000 validation and 10,000 test images. The old quick demonstration is retained only as historical evidence.

The training studies use Fashion-MNIST from Zalando Research (2017), https://github.com/zalandoresearch/fashion-mnist, distributed under the source repository's MIT license.

The official 60,000-image training split is partitioned into 55,000 training and 5,000 validation images with a seeded permutation (42). The official 10,000-image test split is separate. Inputs are grayscale 28x28 images with ten clothing classes.

Images are preloaded, converted to float32, divided by 255 and normalized with mean 0.2860 and standard deviation 0.3530. No augmentation is used. Workers perform in-memory indexing/collation rather than image decoding from disk. This limits how worker-count results generalize to an expensive real-world data pipeline.

All studies use the same records and initialization seed. Training batches are shuffled by a separate seeded generator, whose state is saved for recovery. Validation loss drives ReduceLROnPlateau; test scores do not tune learning rates or select checkpoints.

These low-resolution catalogue images do not establish performance on arbitrary clothing photographs. No personal records are added. Images remain in the ignored repository-level data cache, not in results. The separate music project proposal concerns FMA-small; no music dataset is used in these Fashion-MNIST training studies.
