"""ONE-TIME SETUP: creates this project's own Python environment (.venv inside this folder)
and installs everything Phase 1 needs (MuJoCo, Gymnasium, Stable-Baselines3, torch, pytest ...).

Run it once with any Python 3.10 or newer:
  - IDLE: right-click this file > Edit with IDLE > F5
  - or double-click it in File Explorer
  - or open it in VS Code and press ▶
It takes a few minutes (torch is large). When it says DONE, open scripts\\run_phase1.py and press Run.
Running it again is safe: it just updates the packages.
"""
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

# ---------------- settings ----------------
REBUILD = False          # True = delete .venv and build it again from scratch
EXTRAS = "dev,sim"       # what to install: dev = tests, sim = MuJoCo + RL + video
# ------------------------------------------

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
PY = VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(cmd):
    print("> " + " ".join(map(str, cmd)), flush=True)
    p = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:          # shown live, also in IDLE
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"command failed with exit code {p.returncode}")


def main():
    print(f"Project: {ROOT}\nUsing Python {sys.version.split()[0]} at {sys.executable}\n")
    if sys.version_info < (3, 10):
        raise RuntimeError("Python 3.10 or newer is needed. Install it from python.org and run this again.")
    if REBUILD and VENV_DIR.exists():
        print(f"Deleting old {VENV_DIR} ...")
        shutil.rmtree(VENV_DIR)
    if not PY.exists():
        print(f"Creating the environment in {VENV_DIR} ...", flush=True)
        venv.EnvBuilder(with_pip=True).create(VENV_DIR)
    run([PY, "-m", "pip", "install", "--upgrade", "pip"])
    run([PY, "-m", "pip", "install", "-e", f".[{EXTRAS}]"])
    print(f"\nDONE. The environment is {PY}\n"
          "Next: open scripts\\run_phase1.py and press Run. (In VS Code, if the bottom-right corner doesn't\n"
          "show '.venv', press Ctrl+Shift+P > Python: Select Interpreter > pick the .venv one.)")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        print(f"\nSETUP FAILED: {e}")
    finally:
        if os.name == "nt" and sys.stdin and sys.stdin.isatty() and os.environ.get("TERM_PROGRAM") != "vscode" \
                and "idlelib" not in sys.modules:
            input("\nPress Enter to close this window...")
