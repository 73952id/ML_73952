# Individual-project deployed prototype

The musical-genre prototype is deployed locally on CPU at http://127.0.0.1:8765. It loads the committed trained project model, accepts actual audio, constructs a five-second log-mel spectrogram and returns genre suggestions and review status. The existing interface exports selected tags as CSV.

From the repository root, start it with the course Python environment:

```powershell
.\lab01\.venv\Scripts\python.exe -m project.src.app --port 8765
```

In a second terminal, `python -m project.src.check_deployment` verifies the actual page, configuration and one real audio prediction. The result is recorded in `results/project_deployment.json`, including the tested URL, HTTP statuses, model SHA256, timestamp and output. Verification reads the locally cached FMA audio; it does not upload music to an external server. After a restart the server must be launched again. This is a local deployment, not a public cloud endpoint.

The deployment uses the existing first-version music model. It does not claim that its 80%-accuracy/50%-coverage target is reached.
