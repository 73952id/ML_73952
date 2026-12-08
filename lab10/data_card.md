# Data card

Fashion-MNIST source: https://github.com/zalandoresearch/fashion-mnist (MIT license). Regression uses the first 1,000 images of the official 10,000-image test set, fixed by row ID before testing. The compact fixture includes raw uint8 images, labels and IDs. The network was previously trained on Lab 07's separate training partition; these test rows are not used for gradient updates or calibration.

Preprocessing exactly matches Labs 07/08: grayscale 28x28, divide by 255, subtract 0.2860 and divide by 0.3530, float32. The external API accepts already normalized values and validates their shape, finiteness and allowed range. An included helper normalizes raw pixels. Locust repeatedly sends the first official test image to isolate request handling at a fixed input; this load test does not estimate accuracy or cover all possible client traffic. Raw source, fixture and artifact provenance are recorded in model_config.json.
