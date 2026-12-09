"""Run the test suite (same as typing `pytest` in a terminal).

Press Run (VS Code: the ▶ button top-right, IDLE: F5) or double-click this file.
"""
from _runner import start

# ---------------- settings: edit these, then press Run ----------------
ONLY_FILE = None        # None = all tests, or one file, e.g. "test_phase1.py"
ONLY_MATCHING = None    # None = all, or part of a test name, e.g. "summary"
SHOW_EACH_TEST = True   # list every test with PASSED/FAILED/SKIPPED
SHOW_SKIP_REASONS = True
# ----------------------------------------------------------------------


def main():
    import pytest
    args = ["tests/" + ONLY_FILE if ONLY_FILE else "tests", "-p", "no:cacheprovider"]
    if SHOW_EACH_TEST:
        args.append("-v")
    if SHOW_SKIP_REASONS:
        args.append("-rs")
    if ONLY_MATCHING:
        args += ["-k", ONLY_MATCHING]
    print("> pytest " + " ".join(args) + "\n", flush=True)
    code = pytest.main(args)
    print("\nALL TESTS PASSED" if code == 0 else f"\nSOME TESTS FAILED (pytest exit code {int(code)})")


if __name__ == "__main__":
    start(__file__, main)
