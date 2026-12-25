import csv
import json
import subprocess
import sys
import time
from pathlib import Path
import urllib.request


def wait_for_health(url: str, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("FastAPI server did not become healthy in time.")


def main() -> None:
    concurrencies = [1, 10, 50, 100]
    out_dir = Path("runs/step4_locust")
    out_dir.mkdir(parents=True, exist_ok=True)

    host = "http://127.0.0.1:8000"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    rows = []
    try:
        wait_for_health(f"{host}/health")
        for users in concurrencies:
            prefix = out_dir / f"users_{users}"
            cmd = [
                sys.executable,
                "-m",
                "locust",
                "-f",
                "locustfile.py",
                "--headless",
                "-u",
                str(users),
                "-r",
                str(max(1, users)),
                "-t",
                "15s",
                "--host",
                host,
                "--csv",
                str(prefix),
                "--only-summary",
            ]
            subprocess.run(cmd, check=True)

            stats_path = Path(f"{prefix}_stats.csv")
            with stats_path.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                target = None
                for row in reader:
                    if row.get("Name") == "/predict":
                        target = row
                        break
                if target is None:
                    continue

                rows.append({
                    "concurrency": users,
                    "requests": int(float(target.get("Request Count", 0))),
                    "failures": int(float(target.get("Failure Count", 0))),
                    "rps": round(float(target.get("Requests/s", 0.0)), 2),
                    "p50_ms": round(float(target.get("50%", 0.0)), 2),
                    "p95_ms": round(float(target.get("95%", 0.0)), 2),
                    "p99_ms": round(float(target.get("99%", 0.0)), 2),
                })
    finally:
        server.terminate()
        server.wait(timeout=10)

    (out_dir / "load_test_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (out_dir / "load_test_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["concurrency", "requests", "failures", "rps", "p50_ms", "p95_ms", "p99_ms"])
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(
            f"[U={r['concurrency']:3d}] RPS={r['rps']:7.2f} | p50={r['p50_ms']:7.2f} ms | "
            f"p95={r['p95_ms']:7.2f} ms | p99={r['p99_ms']:7.2f} ms | Fail={r['failures']}"
        )


if __name__ == "__main__":
    main()