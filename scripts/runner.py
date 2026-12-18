#!/usr/bin/env python3
# Fixed Runner Script for Single-Approval Execution via run_workflow(ScriptPath=...)
import subprocess
import sys

p = subprocess.run(
    ["bash", "/home/radxa/radxa_amr_v1/scripts/runner.sh"],
    cwd="/home/radxa/radxa_amr_v1",
    capture_output=True,
    text=True,
    timeout=120,
)
print("RC:", p.returncode)
if p.stdout:
    print(p.stdout, end="")
if p.stderr:
    print("STDERR:", p.stderr, file=sys.stderr)
if p.returncode != 0:
    raise RuntimeError(f"runner.sh exited with code {p.returncode}")
