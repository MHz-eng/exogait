"""Check that everything is installed and the project is found. Run this first.

Press Run (VS Code: the ▶ button top-right, IDLE: F5) or double-click this file.
"""
from _runner import start


def main():
    import importlib
    import sys
    from _runner import ROOT, VENV_PYTHON, in_project_venv

    print(f"Python:       {sys.version.split()[0]}  ({sys.executable})")
    print(f"Project venv: {VENV_PYTHON}  {'(in use)' if in_project_venv() else '(NOT in use)'}")
    print(f"Project:      {ROOT}\n")
    ok = True
    for name, why in [("numpy", "core"), ("scipy", "core"), ("pandas", "core"), ("matplotlib", "plots"),
                      ("h5py", "dataset"), ("pytest", "tests"), ("mujoco", "simulation"),
                      ("gymnasium", "simulation"), ("stable_baselines3", "training"), ("torch", "training"),
                      ("tensorboard", "training graphs"), ("imageio", "videos")]:
        try:
            m = importlib.import_module(name)
            print(f"  OK       {name:18s} {getattr(m, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  MISSING  {name:18s} needed for {why}  ({type(e).__name__})")
    try:
        import imageio_ffmpeg  # noqa: F401
        print("  OK       imageio-ffmpeg     (mp4 videos)")
    except Exception:
        print("  MISSING  imageio-ffmpeg     needed for mp4 videos")

    import exogait
    from exogait.data import default_data_path
    from exogait.sim.reference import REFERENCE_DIR
    print(f"\nexogait package loaded from {exogait.__file__}")
    print(f"Reference gaits: {len(list(REFERENCE_DIR.glob('sid_*.json')))} subjects in {REFERENCE_DIR}")
    data = default_data_path()
    print(f"Figshare .mat:   {'found' if data.exists() else 'not found (only needed for run_baseline.py and 5 dataset tests)'}"
          f"  {data}")
    print("\nAll set." if ok else "\nSome packages are missing: run setup_environment.py once (it installs everything).")


if __name__ == "__main__":
    start(__file__, main)
