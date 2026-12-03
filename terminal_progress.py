"""Small dependency-free terminal progress bar."""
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
        self.tty = self.stream.isatty()
        self.width = 0

    def render(self, detail=""):
        elapsed = max(0, self.clock() - self.started)
        processed = self.done - self.initial
        rate = processed / elapsed if elapsed > 0 else 0
        eta = (self.total - self.done) / rate if rate > 0 else None
        fraction = self.done / self.total if self.total else 1
        filled = int(20 * fraction)
        bar = "#" * filled + "-" * (20 - filled)
        line = (f"{self.label} [{bar}] {fraction:6.1%} "
                f"{self.done}/{self.total} | {rate:.2f}/s | "
                f"elapsed {duration(elapsed)} | ETA {duration(eta)}")
        return line + (" | " + str(detail) if detail else "")

    def show(self, detail=""):
        line = self.render(detail)
        if self.tty:
            limit = max(20, shutil.get_terminal_size((120, 24)).columns - 1)
            line = line[:limit]
            print("\r" + line.ljust(min(max(self.width, len(line)), limit)),
                  end="", file=self.stream, flush=True)
            self.width = len(line)
        else:
            print(line, file=self.stream, flush=True)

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
