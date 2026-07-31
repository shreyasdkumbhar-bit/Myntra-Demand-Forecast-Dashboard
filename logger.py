"""
logger.py  —  timestamped run log + CMD stage display.
"""
import os, datetime

_ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
HERE = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(HERE, f"run_log_{_ts}.txt")

def _write(line):
    print(line, flush=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass

def stage(name):
    """Big visible stage marker in CMD and log."""
    _write(f"\n{'='*56}\n[STAGE] {name}\n{'='*56}")

def log(msg, ok=True):
    tag = "OK  " if ok else "FAIL"
    _write(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {tag} | {msg}")

def fail(msg):
    log(msg, ok=False)

log(f"run started, log = {os.path.basename(LOG_PATH)}")
