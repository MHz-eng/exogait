# How to run exogait without the terminal

## First time only: make the environment

Open **`setup_environment.py`** and run it (IDLE: F5, VS Code: ▶, or double-click it).
It creates the project's own Python environment in `.venv\` inside this folder and installs
everything (MuJoCo, Gymnasium, Stable-Baselines3, torch, pytest). It takes a few minutes and
needs Python 3.10 or newer from python.org. Wait until it says **DONE**.

## Then: run Phase 1

Open **`run_phase1.py`** and press Run. It checks the setup, runs the tests, prints the simulation
settings, simulates and logs each body set-up, plots the episodes and prints a results table,
then says PASS or FAIL for each step. Outputs go to `logs\phase1\`.

## Phase 2: the CPG walking controller

Open **`run_phase2.py`** and press Run. It runs the tests, shows the Matsuoka oscillator and the
left/right coupling, walks the robot for 5 x 20 s, does a push test and a speed/energy sweep,
prints a results table, then says PASS or FAIL for each step. Outputs go to `logs\phase2\`.
Takes about 3-5 minutes. To watch it walk, open **`run_walk_cpg.py`** and press Run.

## The other scripts

| Script | What it does |
|---|---|
| `setup_environment.py` | **Once:** makes `.venv` and installs all packages. |
| `run_phase1.py` | **All of Phase 1 in one go.** |
| `run_phase2.py` | **All of Phase 2 in one go** (CPG walking: oscillator, walk, stability, energy). |
| `run_walk_cpg.py` | Watch the CPG walk in the MuJoCo viewer, or save a video. |
| `run_tune_cpg.py` | Re-tunes the CPG parameters (20-40 min). A tuned set is already included. |
| `run_check_setup.py` | Checks Python, the packages and the project files. |
| `run_tests.py` | Runs all tests (same as `pytest`). |
| `run_view_reference.py` | Plays a patient's recorded gait on the model (no physics). |
| `run_simulation.py` | Physics simulation with logging to `logs\`, live viewer or video. |
| `run_plot_episode.py` | Plots the newest logged episode to a PNG and opens it. |
| `run_train.py` | Trains the PPO policy (saved to `runs\`; stopping early still saves). |
| `run_tensorboard.py` | Opens TensorBoard in your browser to watch training. |
| `run_evaluate.py` | Watches the newest trained policy walk and prints its scores. |
| `run_baseline.py` | Milestone 1 baseline table (needs the 2.9 GB Figshare .mat). |

Each script starts with a settings block. Edit the values, then press Run:

```python
# ---------------- settings: edit these, then press Run ----------------
SUBJECT = 2             # patient 1-50
...
```

`_runner.py` is a helper the scripts share. You don't need to open it.

## VS Code

1. **File > Open Folder** and pick this `exogait` folder (the one holding `run_phase1.py`).
2. After `setup_environment.py` has run, the bottom-right corner should show `.venv`
   (the included `.vscode\settings.json` selects it). If not: **Ctrl+Shift+P** >
   `Python: Select Interpreter` > pick the `.venv` entry. Once only.
3. Open a script and click **▶ Run Python File** (top-right). Stop with the ■/bin icon in the panel.

## IDLE or double-click

IDLE (right-click > Edit with IDLE > F5) and double-click both work. If they start with another
Python, the scripts re-run themselves with `.venv` automatically. A double-clicked window waits
for Enter at the end so you can read the output.

## Where the output goes

All inside this folder: `logs\` (simulation CSVs and plots), `runs\` (trained policies),
`results\` (baseline table), `videos\` if you set a `VIDEO` name like `"videos/walk.mp4"`.
