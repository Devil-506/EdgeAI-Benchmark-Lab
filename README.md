# EdgeAI Benchmark Lab

[← Profil GitHub / GitHub profile](https://github.com/Devil-506)

CPU inference benchmark comparing FP32 and dynamic INT8 PyTorch models.

[![Tests](https://github.com/Devil-506/EdgeAI-Benchmark-Lab/actions/workflows/tests.yml/badge.svg)](https://github.com/Devil-506/EdgeAI-Benchmark-Lab/actions/workflows/tests.yml)

## Does a smaller neural network run faster?

For the first single-item trial on one x86 CPU thread, dynamic INT8 reduced the serialized weights from 70,037 to 22,079 bytes. Median inference time increased from 0.018 to 0.062 ms. Compare across batch sizes before choosing a format for a particular device.

[Validation results](docs/validation.json) · [Experiment code](validation.py) · [Core implementation](main.py)

![CPU benchmark showing latency, model size and output differences](docs/dashboard.png)

## Run the dashboard

From the repository root, use Python 3.11 or 3.12 in a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dashboard.txt
python -m streamlit run dashboard.py
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Open the local URL printed by Streamlit and select **Run CPU benchmark**. The dashboard uses synthetic inputs and needs no credentials.

## How it works

```mermaid
flowchart LR
    N0["Untrained MLP"]
    N1["FP32 and INT8"]
    N2["Warmup and timing"]
    N3["Latency and size report"]
    N0 --> N1 --> N2 --> N3
```

Randomly initialized MLP → dynamic quantization → latency and serialized size. Warmup precedes timing; output delta is numerical agreement, not task accuracy. Optional ONNX export requires pip install onnx. Raspberry Pi and ONNX export remain unverified. Dynamic quantization API is deprecated in PyTorch 2.10; dependency bounded below 2.11 pending migration.

## Compare your run with the published results

Open **Engineering evidence** to inspect the saved measurements. Select **Run extended validation** to calculate a fresh set under the same conditions. The table shows both runs and their signed differences. Select **Export measurements CSV** to save the comparison. Measurements may vary by machine and library version.

## Reproduce the validation

Repeat FP32/INT8 measurements at batch sizes 1, 8 and 32, with three trials per size and alternating execution order. Record host architecture, runtime versions, quantization backend, latency and numerical deviation. No speedup threshold is asserted because results depend on hardware.

```bash
python -m unittest -v
python -m unittest dashboard_checks -v
python validation.py
```

The [saved report](docs/validation.json) comes from a local run with Python 3.12.14 on x86-64 Linux. Results can vary with hardware and library versions. The screenshot shows the interactive demo, which can use different settings from the validation script.

## Public dataset benchmark: UCI handwritten digits (scikit-learn bundled dataset)

UCI Optical Recognition of Handwritten Digits, https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits; scikit-learn load_digits https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html. Train an MLP on the bundled 1,797-example subset and quantify the actual classification accuracy difference between FP32 and INT8. No Raspberry Pi claims.

```bash
python -m pip install -r requirements-public.txt
python public_benchmark.py
```

The separate [public benchmark workflow](https://github.com/Devil-506/EdgeAI-Benchmark-Lab/actions/workflows/public-benchmark.yml) downloads public data as needed and publishes only aggregate metrics and dependency versions. The interactive dashboard still uses synthetic data. Raw datasets remain outside version control.

## Measured public benchmark (18 December 2026)

FP32 accuracy **97.33%**, INT8 **97.11%**, 450 held-out samples. Serialized state decreased from 71,573 to 22,463 bytes; median latency increased from 0.031108 to 0.119608 ms on the x86 runner. Quantization is not automatically a speedup.

[Permanent aggregate report](docs/public-benchmark-2026-12-18.json) · [Successful CI execution](https://github.com/Devil-506/EdgeAI-Benchmark-Lab/actions/runs/50263382834). This is a research benchmark, not clinical or embedded-device validation.

## Physical Raspberry Pi 4 measurement protocol

Run on your own Raspberry Pi 4 Model B with a supported 64-bit OS, using a Python environment compatible with the declared dependencies. The benchmark refuses to label an x86 runner as a Pi. It records board identity from the device tree, architecture, RAM, software versions, CPU temperature when available, and actual trained-model latency and accuracy.

```sh
python -m pip install -r requirements-public.txt
python device_benchmark.py --require-pi4 --output pi4-results.json
```

Keep the same cooling and power configuration across runs; perform three runs and report each result. If dynamic quantization is unavailable on the installed ARM runtime, report that failure rather than silently switching hardware. This does not measure sensor acquisition, network, LLM inference, or whole-device power. No Pi 4 results are claimed until a physical run succeeds.

## Scope and development

This educational prototype was developed with AI assistance. It has no clinical validation and should never guide patient care or safety-critical decisions. See the [security notes](SECURITY.md).

To run the dashboard in Docker, build with `docker build -f Dockerfile.dashboard -t medtech-dashboard .` and start with `docker run --rm -p 127.0.0.1:8501:8501 medtech-dashboard`. Open http://127.0.0.1:8501.
