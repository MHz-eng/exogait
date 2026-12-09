"""Shared helper for the run_*.py scripts in scripts\\ and scripts\\tools\\. You never need to open or run this file.

It lets every run_*.py script work when you press Run in VS Code or IDLE, or
double-click it in File Explorer, with no terminal commands:

- finds the project folder from this file's location, so the current folder never matters;
- makes `import exogait` work straight from src/ (no `pip install -e .` needed);
- if the script was started by a Python that is not your project venv (IDLE, double-click),
  it re-runs itself with the venv's Python so MuJoCo, torch etc. are found;
- keeps the window open at the end after a double-click, so you can read the output.
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
import traceback
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent       # exogait\scripts
ROOT = SCRIPTS.parent                           # the exogait project folder

# The project's own environment, made by setup_environment.py (inside this folder).
VENV_PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
SRC = ROOT / "src"
EXPERIMENTS = ROOT / "experiments"
_CHILD_FLAG = "EXOGAIT_RUNNER_CHILD"


def _setup_paths() -> None:
    for p in (SRC, EXPERIMENTS, ROOT, SCRIPTS, SCRIPTS / "tools"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    os.chdir(ROOT)  # logs\, results\ and videos are always created inside the project folder


def in_project_venv() -> bool:
    """True if this script is running inside the venv that VENV_PYTHON belongs to."""
    venv_dir = VENV_PYTHON.parent.parent   # ...\.venv
    return os.path.normcase(os.path.abspath(sys.prefix)) == os.path.normcase(os.path.abspath(venv_dir))


def _double_clicked() -> bool:
    """True when started from File Explorer (a console window that closes at the end)."""
    if os.environ.get(_CHILD_FLAG):
        return False
    in_ide = (os.environ.get("TERM_PROGRAM") == "vscode" or "VSCODE_PID" in os.environ
              or "idlelib" in sys.modules or "PYCHARM_HOSTED" in os.environ
              or "SPYDER_ARGS" in os.environ)
    return os.name == "nt" and not in_ide and sys.stdin is not None and sys.stdin.isatty()


def _pause_if_needed() -> None:
    if _double_clicked():
        try:
            input("\nFinished. Press Enter to close this window...")
        except EOFError:
            pass


def _rerun_with_venv(script: str) -> bool:
    """Re-run `script` with VENV_PYTHON if we're on a different interpreter. Returns True if it did."""
    if os.environ.get(_CHILD_FLAG) or in_project_venv():
        return False
    if not VENV_PYTHON.exists():
        print("The project environment (.venv) doesn't exist yet, so it's being created now.\n"
              "This happens once and takes a few minutes.\n", flush=True)
        sys.path.insert(0, str(ROOT))
        import setup_environment
        setup_environment.main()
        if not VENV_PYTHON.exists():
            raise RuntimeError("setup_environment.py did not create .venv")
        print("\nEnvironment ready. Now running your script.\n", flush=True)
    print(f"Switching to the project venv: {VENV_PYTHON}\n", flush=True)
    env = dict(os.environ, **{_CHILD_FLAG: "1", "PYTHONUNBUFFERED": "1"})
    # Pipe the output through this process so it also shows up in IDLE's shell window.
    proc = subprocess.Popen([str(VENV_PYTHON), script], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()
    print(f"\n(exit code {proc.returncode})")
    return True


def to_args(**settings) -> list[str]:
    """Turn settings into command-line flags: subject=2 -> --subject 2, mirror=True -> --mirror.
    False and None are left out. Lists become several values. Keys are lower_case."""
    out: list[str] = []
    for key, value in settings.items():
        flag = "--" + key.replace("_", "-")
        if value is None or value is False:
            continue
        if value is True:
            out.append(flag)
        elif isinstance(value, (list, tuple)):
            out += [flag, *map(str, value)]
        else:
            out += [flag, str(value)]
    return out


def run_experiment(module_name: str, argv: list[str]) -> None:
    """Call experiments/<module_name>.py's main() as if it was run from a terminal with argv."""
    module = importlib.import_module(module_name)
    print(f"> python experiments/{module_name}.py {' '.join(argv)}\n", flush=True)
    sys.argv = [str(EXPERIMENTS / f"{module_name}.py"), *argv]
    module.main()


def start(script: str, body) -> None:
    """Entry point used by every run_*.py: start(__file__, main)."""
    try:
        switched = _rerun_with_venv(script)
    except Exception as e:  # noqa: BLE001
        print(f"\nCould not create the environment: {e}\n"
              "Scroll up for pip's error. Python 3.10-3.13 from python.org is needed.")
        _pause_if_needed()
        return
    if switched:
        _pause_if_needed()
        return
    _setup_paths()
    try:
        body()
    except SystemExit as e:  # argparse errors or sys.exit() inside an experiment
        if e.code not in (0, None):
            print(f"\nStopped (exit code {e.code}). Check the settings at the top of the script.")
    except KeyboardInterrupt:
        print("\nStopped by you.")
    except ModuleNotFoundError as e:
        traceback.print_exc()
        print(f"\nMissing package '{e.name}'. The script is probably running with the wrong Python.\n"
              f"  This Python: {sys.executable}\n  Expected:    {VENV_PYTHON}\n"
              "  If .venv doesn't exist yet, run setup_environment.py once.\n"
              "  In VS Code: Ctrl+Shift+P > 'Python: Select Interpreter' > pick the .venv one.\n"
              "  Or run scripts\\tools\\run_check_setup.py to see what's installed.")
    except Exception:
        traceback.print_exc()
        print("\nThe script stopped with the error above.")
    finally:
        _pause_if_needed()


def save_results(phase: str, files) -> Path:
    """Copy a phase's headline outputs (results table, plots) from logs\\<phase> to results\\<phase>.
    logs\\ holds every raw episode and is rewritten on each run; results\\ keeps the summary."""
    import shutil
    dest = ROOT / "results" / phase
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:  # a path, or (path, new file name)
        f, name = (Path(f[0]), f[1]) if isinstance(f, tuple) else (Path(f), Path(f).name)
        if f.exists():
            shutil.copy2(f, dest / name)
    return dest


def newest(pattern: str, folder: Path) -> Path | None:
    """Most recently modified file or folder matching pattern under folder (searched recursively), or None."""
    hits = [p for p in folder.rglob(pattern)] if folder.exists() else []
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None
