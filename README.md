# EdgeAI Benchmark Lab

CPU inference benchmark comparing FP32 and dynamic INT8 PyTorch models.

**Status:** Educational engineering prototype with a synthetic interactive demo and a separate public-dataset benchmark. AI-assisted implementation; review before claiming independent authorship. Not clinically validated or suitable for patient care or safety-critical deployment.

## Quick start

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python main.py
python -m unittest -v
```

## Architecture and methods

Randomly initialized MLP → dynamic quantization → latency and serialized size. Warmup precedes timing; output delta is numerical agreement, not task accuracy. Optional ONNX export requires pip install onnx. Raspberry Pi and ONNX export remain unverified. Dynamic quantization API is deprecated in PyTorch 2.10; dependency bounded below 2.11 pending migration.

## Validation

Automated checks in test_main.py; CI uses Python 3.11. Synthetic experiments are not evidence of clinical performance.

## Next steps

Validate on appropriately licensed real-world data or hardware, document failure modes and verify security and performance. Never commit patient data or secrets.


## Interactive dashboard — Quantization benchmark studio

Measure CPU inference latency, p95, serialized state size and numerical discrepancy for FP32 and INT8 models on the machine running the dashboard.

```bash
python -m pip install -r requirements-dashboard.txt
python -m streamlit run dashboard.py
```

Open the local URL printed by Streamlit (normally http://127.0.0.1:8501). Light/dark themes are available in Streamlit settings. No credentials or patient data are required. The dashboard uses the same computational functions as the CLI.

Run dashboard checks with `python -m unittest dashboard_checks -v`. CI runs both core and dashboard tests. No hosted deployment or clinical validation is claimed.

[![Tests](https://github.com/Devil-506/EdgeAI-Benchmark-Lab/actions/workflows/tests.yml/badge.svg)](https://github.com/Devil-506/EdgeAI-Benchmark-Lab/actions/workflows/tests.yml)


## V3 — Reproducible engineering evidence

Repeat FP32/INT8 measurements at batch sizes 1, 8 and 32, with three trials per size and alternating execution order. Record host architecture, runtime versions, quantization backend, latency and numerical deviation. No speedup threshold is asserted because results depend on hardware.

Run `python validation.py` after installing the core requirements. The Tests workflow also uploads the generated JSON and installed dependency versions as the **engineering-evidence** artifact. Results are computed, not hard-coded; artifacts expire after 30 days.

### Local dashboard container

```bash
docker build -f Dockerfile.dashboard -t medtech-dashboard .
docker run --rm -p 127.0.0.1:8501:8501 medtech-dashboard
```

Open http://127.0.0.1:8501. A manually triggered container smoke-test workflow is included. No public deployment is implied. See [security notes](SECURITY.md).


## V4 — Edge inference performance console

Configure iterations → measure FP32 and INT8 → compare trade-offs

```mermaid
flowchart LR
    N0["Untrained MLP"]
    N1["FP32 and INT8"]
    N2["Warmup and timing"]
    N3["Latency and size report"]
    N0 --> N1 --> N2 --> N3
```

Project-specific accent, native light/dark mode, interactive engineering evidence and JSON export. The [Browser demonstration workflow](https://github.com/Devil-506/EdgeAI-Benchmark-Lab/actions/workflows/browser.yml) generates real desktop and mobile screenshots by executing the main demo. Download the application-screenshots artifact from a successful run. Browser smoke checks are not a full usability audit.


## V5 — Public dataset benchmark: UCI handwritten digits (scikit-learn bundled dataset)

UCI Optical Recognition of Handwritten Digits, https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits; scikit-learn load_digits https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html. Train an MLP on the bundled 1,797-example subset and quantify the actual classification accuracy difference between FP32 and INT8. No Raspberry Pi claims.

```bash
python -m pip install -r requirements-public.txt
python public_benchmark.py
```

The separate [public benchmark workflow](https://github.com/Devil-506/EdgeAI-Benchmark-Lab/actions/workflows/public-benchmark.yml) downloads public data as needed and publishes only aggregate metrics and dependency versions. The interactive dashboard still uses synthetic data. No results are asserted until the workflow has actually completed. Raw datasets remain outside version control.
