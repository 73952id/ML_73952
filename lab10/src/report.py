"""Write the seven manual sections from actual tests, measurements and logs."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'


def main():
    model=json.loads((ROOT/'model_config.json').read_text())
    xml=ET.parse(OUT/'pytest.xml').getroot();suite=xml.find('testsuite') if xml.tag=='testsuites' else xml
    properties={p.attrib['name']:p.attrib['value'] for p in suite.findall('./properties/property')}
    regression_accuracy=float(properties['regression_accuracy'])
    loads=pd.read_csv(OUT/'load_summary.csv')
    offline=json.loads((ROOT.parent/'lab09/results/latency.json').read_text())
    ort_rounds=pd.read_csv(ROOT.parent/'lab09/results/runtime_rounds.csv')
    ort_median=float(ort_rounds.onnxruntime.median())
    ci=json.loads((OUT/'ci_runs.json').read_text()) if (OUT/'ci_runs.json').exists() else []
    monitoring=json.loads((OUT/'monitoring_demo.json').read_text())
    deployment=json.loads((ROOT.parent/'project/results/project_deployment.json').read_text())
    table='| Users | Requests | Failures | p50 ms | p95 ms | p99 ms | Requests/s |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for r in loads.to_dict('records'):
        table+=f"| {r['users']} | {r['requests']} | {r['failures']} | {r['p50_ms']:.1f} | {r['p95_ms']:.1f} | {r['p99_ms']:.1f} | {r['requests_per_second']:.2f} |\n"
    ci_text='GitHub execution evidence is pending the first remote run.'
    if ci:
        ci_text='\n'.join(f"- [{r['label']}]({r['html_url']}): **{r['conclusion']}**, commit `{r['head_sha'][:7]}`." for r in ci)
    text=f'''# Lab 10: Deployment and MLOps

## 1. Artifact and schemas

I selected the Lab 08 FP32 ONNX teacher. It already had verified numerical agreement and low measured CPU latency. Its full-test accuracy was {model['lab08_accuracy']:.2%}. The artifact and regression-fixture hashes are fixed in model_config.json.

Input is a JSON object with one image: 28 rows of 28 grayscale numbers normalized using `(pixel/255 - .2860)/.3530`. Valid values are approximately [-0.810198, 2.022663]. The service converts them to contiguous float32 with shape 1x1x28x28. Output is an object containing ten softmax probabilities in Fashion-MNIST class order. They are nonnegative and sum to one within numerical tolerance.

## 2. FastAPI service

The lifespan function creates one ONNX Runtime CPU session before requests begin, using two intra-op threads and one inter-op thread. Ten startup forwards warm the session. GET /health reports readiness; POST /predict validates and predicts. Model construction is outside the request handler and no training occurs at serving time.

Wrong dimensions, ragged arrays, out-of-range values, nonfinite values, nonnumeric/boolean values, missing fields and malformed JSON return HTTP 400 with a readable detail. A handler converts FastAPI's request-validation errors to the 400 status requested by the manual. The synchronous prediction endpoint runs through FastAPI's worker-thread mechanism; requests share the same inference session.

## 3. Tests

Local pytest recorded **{suite.attrib['tests']} tests**, **{suite.attrib['failures']} failures** and **{suite.attrib['errors']} errors**. Tests check normalization endpoints and dtype, invalid raw pixels, health, probability shape/range/sum, session reuse, invalid requests and fixed-data accuracy. A separate controlled assertion supports the manual's intentionally failing CI demonstration.

The regression test sends all 1,000 fixed official test images through TestClient and compares predicted class indices to their labels. Threshold: **{model['lab08_accuracy']:.4f} - 0.02 = {model['regression_threshold']:.4f}**. The measured subset accuracy was **{regression_accuracy:.1%}**, above threshold. This does not mean the unchanged model improved over Lab 08: the subset and full test set contain different numbers of images. No threshold was lowered after observing the result.

## 4. Locust load test

One local uvicorn worker served actual HTTP requests, with request logging and drift checks enabled. Each concurrency target ran with a 20-second duration setting, spawn rate equal to target users/s, 10-50 ms user wait time, and statistics reset after spawning. Both client and server ran on this laptop. Startup and ten HTTP warmup requests preceded collection. Percentiles use Locust's rounded response-time histograms. Load-test logs are kept in .runtime/load-logs so they do not overwrite the separate drift-demonstration evidence.

{table}

Lab 09's main offline PyTorch results were p50 **{offline['p50_ms']:.4f} ms**, p95 **{offline['p95_ms']:.4f} ms**, p99 **{offline['p99_ms']:.4f} ms**. Its matched FP32 ONNX runtime had median-of-round-medians **{ort_median:.4f} ms**. HTTP timing additionally includes request encoding/transport, validation, Python scheduling, queueing and response handling; the main Lab 09 table also uses a different runtime. Therefore the difference is not purely model slowdown or network overhead. Higher concurrency can raise throughput but increases waiting and tail latency. These short loopback runs establish local behavior, not production capacity or statistical certainty.

## 5. GitHub Actions

The workflow is .github/workflows/lab10.yml. On every push, GitHub checks out the repository, sets up Python 3.11, installs lab10/requirements.txt and runs the same pytest suite. The fixed small test fixture and ONNX model are committed, so CI does not download the dataset or retrain a network. A failing pytest exit code fails the job; no continue-on-error is used.

Manual workflow_dispatch has a boolean deliberate_failure. With true, test_deliberate_ci_demonstration fails with an explicit intentional-failure message. Ordinary pushes and manual runs with false keep that switch off. The failed run demonstrates actual test failure, not a simulated red badge or an ignored error.

{ci_text}

## 6. Request monitoring, drift and retraining policy

Every HTTP request is written to logs/requests.jsonl with UTC time, SHA256 input hash, prediction, confidence, server latency, path, status and any drift decision. Health, invalid and unknown requests are also logged; prediction/confidence are null when no prediction exists. Successful prediction hashes use the canonical float32 input bytes; other requests hash raw bodies. Raw image arrays are not stored in these logs. A lock serializes writes inside this single process. Server latency excludes the final log write and network transport.

The reference contains one normalized image-mean feature per image, sampled with seed 42 from 1,000 images inside Lab 07's 55,000-image training split. No test images contribute to the reference. Each nonoverlapping window of 100 successful predictions is compared with this fixed reference using a two-sided KS test. One feature per image avoids treating all 784 correlated pixels as independent samples. Alerts are raised at p < 0.01 and recorded in logs/alerts.jsonl as well as the request's drift field.

The real API demonstration logged **{monitoring['logged_requests_this_run']} requests**: one health request, one invalid request and 200 predictions. The normal held-out window had **p={monitoring['normal_window_p']:.6g}**, no alert. Shifting the same 100 images by +0.5 normalized units, clipped to the valid upper bound, gave **p={monitoring['shifted_window_p']:.6g}**, alert={monitoring['shifted_alert']}. This is simulated brightness drift within the input schema, not actual production failure or three days of observed drift. Exact decisions are saved in results/drift_checks.csv and JSONL logs.

The written policy in retraining_policy.md triggers investigation after drift persists for three consecutive calendar days or fresh labeled accuracy drops by more than five percentage points, from 87.37% to below 82.37%. Three windows are not three days. This lab writes the policy; it does not pretend a three-day scheduler ran. Retraining requires label review, separate evaluation, CI/load checks and approval, with a rollback artifact. Accuracy cannot be inferred from KS or confidence alone.

Two hidden-debt sources are documented: (1) coupling among preprocessing constants, artifact paths and reference versions; (2) monitoring blind spots, correlated traffic and feedback loops from self-labeled predictions. Mean brightness can miss shape/class changes, and repeated testing can cause false alerts. Hashes/tests help but do not eliminate these risks. JSONL storage is a single-worker prototype without production log rotation or coordinated multi-process writes.

## 7. Commit and deployed individual-project prototype

The music project was deployed locally at **{deployment['url']}** and verified at {deployment['verified_at_utc']}. The actual page/config/prediction responses returned **{deployment['page_status']}/{deployment['config_status']}/{deployment['prediction_status']}**. An actual cached FMA test clip (ID {deployment['sample_track_id']}) was sent via HTTP; the prototype returned **{deployment['response']['suggested_genre']}**, status **{deployment['response']['status']}**. The model SHA256 and complete response are recorded in ../project/results/project_deployment.json. Startup and verification commands are in ../project/deployment.md.

This is a local CPU deployment and needs its process to remain running; it is not a public cloud endpoint. The original music model's quality target is still not reached, so this milestone demonstrates working inference/review rather than a new accuracy claim. Docker is optional in the manual. The completed lab, log evidence and deployment verification are committed as the final milestone; current GitHub Actions evidence is retained above.
'''
    (ROOT/'report.md').write_text(text,encoding='utf-8');print('Saved lab10/report.md')


if __name__=='__main__':main()
