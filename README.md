# EdgeAI Benchmark Lab

CPU inference benchmark comparing FP32 and dynamic INT8 PyTorch models.

**Status:** Educational engineering prototype using synthetic data only. AI-assisted implementation; review before claiming independent authorship. Not clinically validated or suitable for patient care or safety-critical deployment.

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
