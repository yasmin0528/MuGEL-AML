"""Low-frequency progress events for stdout and a persistent run log."""
from datetime import datetime
import math
from pathlib import Path
import time


class Progress:
    def __init__(self, path: Path, every: int, interval: float):
        if not isinstance(every,int) or every <= 0 or not math.isfinite(interval) or interval <= 0:
            raise ValueError('log_every must be a positive integer and progress_interval_seconds a positive number')
        self.path = path
        self.every = every
        self.interval = interval

    def event(self, phase: str, **fields):
        now = datetime.now().astimezone().isoformat(timespec='seconds')
        detail = ' '.join(f'{key}={value}' for key, value in fields.items())
        line = f'{now} progress phase={phase} {detail}'.rstrip()
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(line+'\n')
        print(line, flush=True)

    def start(self, phase: str, total: int, **fields):
        started = last = time.monotonic()
        self.event(phase, state='start', done=0, total=total, **fields)

        def update(done: int, *, force: bool = False, **extra):
            nonlocal last
            now = time.monotonic()
            if not (force or done == total or done % self.every == 0 or now-last >= self.interval):
                return
            elapsed = now-started
            rate = done/max(elapsed,1e-9)
            eta = '0.0' if done == total else f'{(total-done)/rate:.1f}' if done else 'unknown'
            self.event(phase, state='complete' if done == total else 'running', done=done, total=total,
                       percent=f'{100*done/total if total else 100:.2f}', elapsed_s=f'{elapsed:.1f}',
                       rate_per_s=f'{rate:.2f}', eta_s=eta, **fields, **extra)
            last = now

        if total == 0:
            update(0)
        return update
