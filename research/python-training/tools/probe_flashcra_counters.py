"""Capability probe only: do not change device profiling permissions."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
command = ["ncu", "--metrics", "dram__bytes.sum", "--launch-count", "1", sys.executable,
           "-c", "import torch; x = torch.ones((256, 256), device='cuda'); x @ x; torch.cuda.synchronize()"]
try:
    outcome = subprocess.run(command, capture_output=True, text=True, timeout=30)
    log = outcome.stdout + outcome.stderr
    result = dict(status="DENIED" if "ERR_NVGPUCTRPERM" in log else
                  "AVAILABLE" if outcome.returncode == 0 else "ERROR",
                  code=outcome.returncode, output=log)
except (FileNotFoundError, subprocess.TimeoutExpired) as error:
    result = dict(status="NOT_AVAILABLE", output=str(error))
args.output.write_text(json.dumps(result, indent=2) + "\n")
print(result["status"])
