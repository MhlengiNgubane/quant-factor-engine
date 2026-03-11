"""
utils.py — Logging, config, and shared helpers.
"""
import logging, functools, time, yaml
from pathlib import Path

ROOT = Path(__file__).parent

class SafeStreamHandler(logging.StreamHandler):
    def emit(self, record):
        try:
            msg = self.format(record)
            self.stream.write(msg.encode("utf-8", errors="replace").decode("utf-8") + self.terminator)
            self.flush()
        except Exception:
            self.handleError(record)

def get_logger(name="qfe"):
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = SafeStreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S"))
        logger.addHandler(h); logger.setLevel(logging.INFO)
    return logger

def load_config():
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)

def timer(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        r  = fn(*args, **kwargs)
        get_logger().info(f"{fn.__name__} done in {time.perf_counter()-t0:.2f}s")
        return r
    return wrapper

def ensure_dirs(*paths):
    for p in paths: Path(p).mkdir(parents=True, exist_ok=True)

def annualise(r, periods=252):
    """Annualise a daily return series."""
    import numpy as np
    mu = r.mean() * periods
    sigma = r.std() * (periods ** 0.5)
    return mu, sigma
