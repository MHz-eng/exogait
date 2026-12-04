"""Exports one small JSON reference gait per subject to data/references/.

Run once where the 2.9 GB .mat is available. The simulation then only needs the
JSON files (about 100 kB each), which are committed with the code.
"""
from exogait.data import Dataset
from exogait.sim.reference import REFERENCE_DIR, load_reference, reference_path

if __name__ == "__main__":
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    with Dataset() as ds:
        for sid in range(1, len(ds) + 1):
            try:
                ref = load_reference(sid, ds)
                ref.to_json(reference_path(sid))
                print(f"sID {sid:2d}: stride {ref.stride_time:.2f} s, {ref.stride_length:.2f} m, "
                      f"speed {ref.speed:.2f} m/s, FAC {ref.chars.get('FAC')}")
            except Exception as e:
                print(f"sID {sid}: skipped ({type(e).__name__}: {e})")
