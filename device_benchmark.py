"""Device-side reproducible benchmark; only reports measured values on the host."""
import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from public_benchmark import run

def read_optional(path):
    try:
        return Path(path).read_text().strip("\x00\n ")
    except OSError:
        return None

def host_info():
    model=read_optional("/proc/device-tree/model") or read_optional("/sys/firmware/devicetree/base/model")
    mem=read_optional("/proc/meminfo")
    total_kib=next((int(line.split()[1]) for line in mem.splitlines() if line.startswith("MemTotal:")),None) if mem else None
    return {"machine":platform.machine(),"processor":platform.processor(),"os":platform.platform(),
            "board_model":model,"ram_total_kib":total_kib,"python":sys.version.split()[0]}

def temp_c():
    raw=read_optional("/sys/class/thermal/thermal_zone0/temp")
    try:return float(raw)/1000 if raw is not None else None
    except ValueError:return None

def is_pi4(host):
    return "Raspberry Pi 4 Model B" in (host.get("board_model") or "") and host.get("machine") in ("aarch64","armv7l")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--require-pi4",action="store_true")
    p.add_argument("--output",type=Path,default=Path("device-benchmark.json"))
    args=p.parse_args()
    host=host_info()
    if args.require_pi4 and not is_pi4(host):p.error("This is not a verified Raspberry Pi 4 Model B host.")
    before=temp_c();start=time.perf_counter()
    report=run()
    result={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"host":host,
            "pi4_identified_by_device_tree":is_pi4(host),"temperature_before_c":before,
            "temperature_after_c":temp_c(),"total_experiment_seconds":time.perf_counter()-start,
            "benchmark":report,"scope":"CPU model inference only; not end-to-end latency or power consumption. Device-tree identity is host-reported."}
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(args.output)

if __name__=="__main__":main()
