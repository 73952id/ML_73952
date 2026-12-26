# Current local deployment

The app loads the three-segment INT8 model configured in results/model_config.json. It reads three five-second fragments, averages genre probabilities and returns a suggested genre, confidence and review status. Original audio files are unchanged; confirmed tags can be exported to CSV.

From the repository root:

```powershell
.\lab01\.venv\Scripts\python.exe -m project.src.app --port 8765
```

In another terminal, `python -m project.src.check_deployment` verifies page/config/prediction responses over HTTP and saves results/project_deployment.json. It uses an already cached local test clip; it does not fetch audio or send it externally. The service must stay running to accept requests.

The recorded verification belongs to the current model hash. It is an actual one-file HTTP check, not an end-to-end latency benchmark or a claim that the proposal quality target is met. results/multisegment/local_latency.json measures model inference from ready spectrograms separately. Older deployment records in results/pilot and results/single_segment are historical.

The optional CLI --hardening mode uses RMS preprocessing and requires review. It is separate from the default app deployment and its full-test measurements.
