# How to run exogait (no terminal needed)

## The folder

```
exogait\                      <- open THIS folder in VS Code
  setup_environment.py        run once: makes .venv and installs everything
  scripts\
    run_phase1.py             Phase 1: simulation foundation, all in one go
    run_phase2.py             Phase 2: CPG walking controller, all in one go
    run_phase3.py             Phase 3: RL-only walking controller (PPO), all in one go
    tools\                    extra scripts (viewer, tuning, tests, training ...)
  logs\phase1\ ... logs\phase3\        raw output of every run (rewritten each time)
  results\phase1\ ... results\phase3\  results tables, plots, tuned CPG parameters, trained policy
  src\exogait\                the code (simulation, controllers)
  experiments\                the experiment programs the scripts call
  tests\                      automatic tests
  data\references\            the 50 patients' reference gaits
  docs\                       reference figures
  .venv\                      the project's Python (made by setup_environment.py)
```

Later phases are added to this same folder as `scripts\run_phase4.py`, `logs\phase4\`, `results\phase4\` and so on.

## First time only: make the environment

Open **`setup_environment.py`** and press Run (VS Code: ▶ top-right). It creates `.venv\` inside this
folder and installs MuJoCo, Gymnasium, Stable-Baselines3, torch and pytest. It takes a few minutes and
needs Python 3.10 to 3.13 from python.org. Wait until it says **DONE**.

## Phase 1

Open **`scripts\run_phase1.py`** and press Run. It checks the setup, runs the tests, prints the simulation
settings, simulates and logs each body set-up, plots the episodes and prints a results table, then says
PASS or FAIL for each step. Raw logs go to `logs\phase1\`, the table and plots to `results\phase1\`.

## Phase 2: the CPG walking controller

Open **`scripts\run_phase2.py`** and press Run. It runs the tests, shows the Matsuoka oscillator and the
left/right coupling, walks the robot for 5 x 20 s, does a push test and a speed/energy sweep, prints a
results table, then says PASS or FAIL for each step. Raw logs go to `logs\phase2\`, the table and plots to
`results\phase2\`. Takes about 5-10 minutes. To watch it walk, open **`scripts\tools\run_walk_cpg.py`**.

Since 26 December it runs the **human-like walker on the 3D body** (`WALKER = "3d"` at the top): it can
move and fall sideways, and it was tuned to healthy human gait. Set `WALKER = "2d"` for the original
Phase 2 walker on the 2D body. To see the sideways sway, set `CAMERA = "front3q"` in `run_walk_cpg.py`.

### How human is it?

Open **`scripts\tools\run_human_gait_check.py`** and press Run (about 5-10 minutes). It measures the 3D walker
and the original 2D walker against 118 healthy adults (29 measures), tests both with neural noise,
rhythm kicks and pushes, and switches each part of the controller off in turn to show what it is for.
Tables and figures go to `results\phase2\human\`. The methods and the reasons for them are in
`docs\phase2\METHODOLOGY_3D.md`. To tune it again (another patient, another idea), use
**`scripts\tools\run_tune_cpg3d.py`** (1-2 hours).

### Phase 2 extension: left/right coupling

Open **`scripts\tools\run_cpg_coupling.py`** and press Run. It compares three ways of coupling the two
legs' CPGs: the Phase 2 baseline (w_lr = 0.5), the same oscillator with w_lr tuned, and the biologically
based commissural CPG (V0D / V0V / V3 crossed pathways between the legs plus hip and load feedback, after
Danner et al. 2016/2017 and Rybak et al. 2024). It also sweeps w_lr, knocks out each pathway, and tries a
weaker paretic side. Takes about 5-10 minutes with every step on (switch steps off at the top). Raw output
goes to `logs\phase2\coupling\`, tables and figures to `results\phase2\coupling\`. The tuned walkers are
`results\phase2\cpg_params_matsuoka_leg.json` and `results\phase2\cpg_params_commissural.json`. To watch
one walk, set `PARAMS` in `run_walk_cpg.py` to that file. Set `RETUNE = True` to tune them again (30-60 min).

### Gait decisions from human biomechanics

Open **`scripts\tools\run_biomech_analysis.py`** and press Run. It measures the 50 stroke subjects
against healthy gait, then walks the CPG three ways (no knee yield, the current knee yield, and the
biomechanics rules) and scores each against human walking at 1 kHz: flight, foot rebounds, double
support, impact, knee at heel strike, push-off, CoM bounce. About 4 minutes. Table and figures go to
`results\biomech\`; the reasoning is in `docs\biomech\README.md`.

## Phase 3: the RL-only walking controller

Open **`scripts\run_phase3.py`** and press Run. A trained policy is already included
(`results\phase3\policy\`), so by default it does not train: it runs the tests, shows the learning
curve, walks the policy for 10 x 20 s from starts it never trained on, walks the Phase 2 CPG from the
same starts with the same measurements, runs the same push test on both, prints a table of RL only
next to CPG only, then says PASS or FAIL for each step. Takes about 3-5 minutes. Raw logs go to `logs\phase3\`, the table and plots to `results\phase3\`.

To train your own policy, set `TRAIN = True` at the top. Training runs go to `logs\phase3\runs\`
and the finished policy replaces the one in `results\phase3\policy\`. On a laptop CPU it takes
roughly 30-60 minutes for the default 1.5 M steps (38 minutes on a 4-core cloud machine).
You can stop it any time (■ button): what it has learned so far is saved and tested. Watch training live with `scripts\tools\run_tensorboard.py`, and watch the policy
walk with **`scripts\tools\run_walk_rl.py`**.

## The extra scripts in `scripts\tools\`

| Script | What it does |
|---|---|
| `run_walk_cpg.py` | Watch the CPG walk in the MuJoCo viewer (3D walker by default), or save a video. |
| `run_cpg_coupling.py` | Left/right coupling study: baseline vs tuned w_lr vs commissural CPG (5-10 min). |
| `run_biomech_analysis.py` | Scores the CPG walker against human gait biomechanics and tests the biomechanics rules (4 min). |
| `run_walk_rl.py` | Watch the Phase 3 RL-only policy walk in the MuJoCo viewer, or save a video. |
| `run_human_gait_check.py` | Measures the 3D walker against healthy gait, noise, pushes, and with parts switched off (5-10 min). |
| `run_tune_cpg3d.py` | Tunes the 3D walker towards healthy gait (1-2 hours). A tuned set is already included. |
| `run_tune_cpg.py` | Re-tunes the original 2D walker (20-40 min). A tuned set is already in `results\phase2\`. |
| `run_check_setup.py` | Checks Python, the packages and the project files. |
| `run_tests.py` | Runs all tests (same as `pytest`). |
| `run_view_reference.py` | Plays a patient's recorded gait on the model (no physics). |
| `run_simulation.py` | Physics simulation with logging to `logs\phaseN\`, live viewer or video. |
| `run_plot_episode.py` | Plots the newest logged episode to a PNG and opens it. |
| `run_train.py` | Trains the older imitation policy (copies the patient's gait; `CONTROLLER = "rl_only"` trains the Phase 3 one). Saved to `logs\phase3\runs\`. |
| `run_tensorboard.py` | Opens TensorBoard in your browser to watch training. |
| `run_evaluate.py` | Watches the newest trained policy walk and prints its scores. |
| `run_baseline.py` | Milestone 1 baseline table (needs the 2.9 GB Figshare .mat). |

Each script starts with a settings block. Edit the values, then press Run:

```python
# ---------------- settings: edit these, then press Run ----------------
SUBJECT = 2             # patient 1-50
...
```

`scripts\_runner.py` (and its small twin in `tools\`) is a helper the scripts share. You don't need to open it.

## VS Code

1. **File > Open Folder** and pick the `exogait` folder (the one holding `setup_environment.py`).
2. After `setup_environment.py` has run, the bottom-right corner should show `.venv`
   (the included `.vscode\settings.json` selects it). If not: **Ctrl+Shift+P** >
   `Python: Select Interpreter` > pick the `.venv` entry. Once only.
3. Open a script and click **▶ Run Python File** (top-right). Stop with the ■/bin icon in the panel.

It doesn't matter which folder VS Code's terminal is in: every script finds the project folder by itself.

## IDLE or double-click

IDLE (right-click > Edit with IDLE > F5) and double-click both work. If they start with another
Python, the scripts re-run themselves with `.venv` automatically. A double-clicked window waits
for Enter at the end so you can read the output.
