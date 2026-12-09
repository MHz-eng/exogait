"""Open TensorBoard in your browser to watch training (ep_rew_mean, ep_len_mean).

Press Run (VS Code: the ▶ button top-right, IDLE: F5) or double-click this file.
Leave it running while you look; stop it with the ■ button or Ctrl+C (or close the window).
"""
from _runner import start

# ---------------- settings: edit these, then press Run ----------------
LOG_FOLDER = "logs/phase3/runs"
PORT = 6006
# ----------------------------------------------------------------------


def main():
    import time
    import webbrowser
    from tensorboard import program
    tb = program.TensorBoard()
    tb.configure(argv=[None, "--logdir", LOG_FOLDER, "--port", str(PORT)])
    url = tb.launch()
    print(f"TensorBoard is at {url}  (stop this script to close it)", flush=True)
    webbrowser.open(url)
    while True:
        time.sleep(1)


if __name__ == "__main__":
    start(__file__, main)
