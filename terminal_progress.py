"""Small dependency-free terminal progress bar."""
import os
import shutil
import sys
import time


def duration(seconds):
    if seconds is None:
        return "--:--"
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class Progress:
    def __init__(self, label, total, initial=0, stream=None, clock=time.monotonic):
        self.label = label
        self.total = max(0, total)
        self.done = self.initial = max(0, min(initial, self.total))
        self.stream = sys.stdout if stream is None else stream
        self.clock = clock
        self.started = clock()
        self.tty = self.stream.isatty() and os.environ.get('PDF_PROGRESS_PLAIN') != '1'
        self.width = 0

    def render(self, detail="", limit=None):
        elapsed = max(0, self.clock() - self.started)
        processed = self.done - self.initial
        rate = processed / elapsed if elapsed > 0 else 0
        eta = (self.total - self.done) / rate if rate > 0 else None
        fraction = self.done / self.total if self.total else 1
        filled = int(20 * fraction)
        bar = "#" * filled + "-" * (20 - filled)
        # Keep the current task before the timing metrics; reserve space for counters.
        head = f"{self.label} {self.done}/{self.total} {fraction:5.1%}"
        tail = f" | [{bar}] {rate:.2f}/s | elapsed {duration(elapsed)} | ETA {duration(eta)}"
        task = str(detail)
        if limit is not None:
            available = limit - len(head) - len(tail) - 3
            if available < 24:
                tail = f" | {rate:.2f}/s ETA {duration(eta)}"
                available = limit - len(head) - len(tail) - 3
            if available < 12:
                tail = f" | ETA {duration(eta)}"
                available = limit - len(head) - len(tail) - 3
            if len(task) > max(0, available):
                n = max(0, available)
                task = task[:max(0,n-3)] + ('...' if n>=3 else '')
        return head + (" | " + task if task else "") + tail

    def show(self, detail=""):
        if self.tty:
            limit = max(20, shutil.get_terminal_size((120, 24)).columns - 1)
            line = self.render(detail, limit=limit)[:limit]
            print("\r" + line.ljust(min(max(self.width, len(line)), limit)),
                  end="", file=self.stream, flush=True)
            self.width = len(line)
        else:
            print(self.render(detail), file=self.stream, flush=True)

    def begin(self, detail=""):
        # In a terminal show the active request before the server replies.
        if self.tty or self.done == self.initial:
            self.show(detail)

    def advance(self, detail=""):
        self.done = min(self.total, self.done + 1)
        self.show(detail)

    def log(self, message):
        if self.tty and self.width:
            print("\r" + " " * self.width + "\r", end="", file=self.stream, flush=True)
            self.width = 0
        print(message, file=self.stream, flush=True)

    def finish(self, message=""):
        if self.tty and self.width:
            print(file=self.stream, flush=True)
            self.width = 0
        if message:
            print(message, file=self.stream, flush=True)
