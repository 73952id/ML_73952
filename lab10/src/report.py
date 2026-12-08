"""Write sections 1-5 from the saved model, tests, load results and CI runs."""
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
    table='| Users | Requests | Failures | p50 ms | p95 ms | p99 ms | Requests/s |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for r in loads.to_dict('records'):
        table+=f"| {r['users']} | {r['requests']} | {r['failures']} | {r['p50_ms']:.1f} | {r['p95_ms']:.1f} | {r['p99_ms']:.1f} | {r['requests_per_second']:.2f} |\n"
    ci_text='GitHub execution evidence is pending the first remote run.'
    if ci:
        ci_text='\n'.join(f"- [{r['label']}]({r['html_url']}): **{r['conclusion']}**, commit `{r['head_sha'][:7]}`." for r in ci)
    text=f'''# Lab 10: Deployment and MLOps - sections 1-5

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

One local uvicorn worker served actual HTTP requests. Each concurrency target ran with a 20-second duration setting, spawn rate equal to target users/s, 10-50 ms user wait time, and statistics reset after spawning. Both client and server ran on this laptop. Startup and ten HTTP warmup requests preceded collection. Percentiles use Locust's rounded response-time histograms.

{table}

Lab 09's main offline PyTorch results were p50 **{offline['p50_ms']:.4f} ms**, p95 **{offline['p95_ms']:.4f} ms**, p99 **{offline['p99_ms']:.4f} ms**. Its matched FP32 ONNX runtime had median-of-round-medians **{ort_median:.4f} ms**. HTTP timing additionally includes request encoding/transport, validation, Python scheduling, queueing and response handling; the main Lab 09 table also uses a different runtime. Therefore the difference is not purely model slowdown or network overhead. Higher concurrency can raise throughput but increases waiting and tail latency. These short loopback runs establish local behavior, not production capacity or statistical certainty.

## 5. GitHub Actions

The workflow is .github/workflows/lab10.yml. On every push, GitHub checks out the repository, sets up Python 3.11, installs lab10/requirements.txt and runs the same pytest suite. The fixed small test fixture and ONNX model are committed, so CI does not download the dataset or retrain a network. A failing pytest exit code fails the job; no continue-on-error is used.

Manual workflow_dispatch has a boolean deliberate_failure. With true, test_deliberate_ci_demonstration fails with an explicit intentional-failure message. Ordinary pushes and manual runs with false keep that switch off. The failed run demonstrates actual test failure, not a simulated red badge or an ignored error.

{ci_text}

Sections 6-7, including drift monitoring, request logging and retraining policy, are outside this version.
'''
    (ROOT/'report.md').write_text(text,encoding='utf-8');print('Saved lab10/report.md')


if __name__=='__main__':main()
