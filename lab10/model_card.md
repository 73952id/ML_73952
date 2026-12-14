# Model card

Selected artifact: `lab08/results/models/baseline.onnx`, Lab 08 FP32 export of the Lab 07 Fashion-MNIST teacher (1,018,858 parameters). This artifact was validated against PyTorch and had 87.37% accuracy on the full 10,000-image Lab 08 test set. It was chosen for its measured CPU latency and straightforward ONNX Runtime serving. The fixed-1000 regression threshold is 85.37%, two percentage points below the Lab 08 accuracy; it is not tuned to the subset outcome.

One ONNX Runtime CPU session is loaded in the FastAPI lifespan and reused for all requests, with two intra-op and one inter-op threads. Input: 1x1x28x28 float32 normalized grayscale. Stable softmax converts ten logits to ten class probabilities. Class order: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.

The regression subset accuracy and the full Lab 08 accuracy have different denominators and should not be interpreted as a model improvement. HTTP latency includes serialization, validation, scheduling and queueing; it cannot be equated to an offline model forward. Local Locust shares CPU with the server and is not a production workload. The final service logs requests and applies a two-sided KS test to per-image brightness means against a train-only reference; this limited input-drift signal does not establish accuracy loss or cover every distribution change.
