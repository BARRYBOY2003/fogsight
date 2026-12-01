"""One command for the full simulated system on one laptop:
coordinator + helmet gateway + simulated zone nodes (the broker must already be running).

    python tools/run_sim.py
    python tools/run_sim.py --kill node-a --kill-at 30 --revive-at 60
Then open http://localhost:8000/?helmet=H1 . Ctrl+C stops everything.
Any option after the script name is passed to tools/simulate.py.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    py = sys.executable
    procs = [
        subprocess.Popen([py, "-m", "fogsight.coordinator"], cwd=ROOT),
        subprocess.Popen([py, "-m", "fogsight.helmet_gateway"], cwd=ROOT),
    ]
    time.sleep(1.0)
    procs.append(subprocess.Popen([py, str(ROOT / "tools" / "simulate.py"), *sys.argv[1:]], cwd=ROOT))
    print("\nrunning. helmet app: http://localhost:8000/?helmet=H1   (Ctrl+C to stop)\n")
    try:
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
