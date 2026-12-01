"""Run the Lab 6 training pipeline and all experiment studies in sequence.

This can take a long time because the batch-size and optimizer studies intentionally
train multiple models for the required five- and ten-epoch budgets.
"""
import subprocess, sys
commands = [
    [sys.executable, "src/train.py", "--config", "configs/config.yaml"],
    [sys.executable, "src/studies.py", "profile"],
    [sys.executable, "src/studies.py", "workers"],
    [sys.executable, "src/studies.py", "batch"],
    [sys.executable, "src/studies.py", "optimizers"],
    [sys.executable, "src/studies.py", "accumulation"],
]
for cmd in commands:
    print("\\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
print("\\nAll Lab 6 scripts completed. Inspect outputs/, checkpoints/, and mlruns/.")
