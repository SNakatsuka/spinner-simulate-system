from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Callable, TextIO


@dataclass(frozen=True)
class ProgressEvent:
    """A UI-agnostic progress update emitted by simulation code."""

    phase: str
    completed: int
    total: int
    model: str | None = None
    detail: str | None = None

    @property
    def fraction(self) -> float:
        if self.total <= 0:
            return 1.0
        return min(max(self.completed / self.total, 0.0), 1.0)


ProgressCallback = Callable[[ProgressEvent], None]


class ConsoleProgress:
    """Render compact progress, elapsed time, and ETA to a terminal."""

    def __init__(self, stream: TextIO = sys.stderr) -> None:
        self.stream = stream
        self._started_at: dict[tuple[str | None, str], float] = {}
        self._last_percent: dict[tuple[str | None, str], int] = {}
        self._active_key: tuple[str | None, str] | None = None
        self._rendered_width = 0

    @staticmethod
    def _duration(seconds: float) -> str:
        seconds = max(0, int(round(seconds)))
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"

    def __call__(self, event: ProgressEvent) -> None:
        key = (event.model, event.phase)
        now = time.monotonic()
        self._started_at.setdefault(key, now)

        percent = int(event.fraction * 100)
        is_tty = self.stream.isatty()
        last_percent = self._last_percent.get(key, -1)
        step = 1 if is_tty else 10

        if (
            event.completed not in (0, event.total)
            and percent < last_percent + step
        ):
            return

        if is_tty and self._active_key not in (None, key):
            self.stream.write("\n")
            self._rendered_width = 0

        elapsed = now - self._started_at[key]
        eta = "--:--"
        if event.completed > 0 and event.completed < event.total:
            remaining = elapsed * (event.total - event.completed) / event.completed
            eta = self._duration(remaining)
        elif event.completed >= event.total:
            eta = "done"

        model = f"{event.model:<8}" if event.model else "".ljust(8)
        detail = f"  {event.detail}" if event.detail else ""
        line = (
            f"{model}{event.phase:<12} {percent:3d}% "
            f"{event.completed:,}/{event.total:,} "
            f"elapsed {self._duration(elapsed)} ETA {eta}{detail}"
        )

        if is_tty:
            # A carriage return plus explicit padding works in classic
            # Windows PowerShell, where ANSI erase-line sequences may be
            # printed literally instead of being interpreted.
            width = max(self._rendered_width, len(line))
            self.stream.write("\r" + line.ljust(width))
            self._rendered_width = width
            if event.completed >= event.total:
                self.stream.write("\n")
                self._active_key = None
                self._rendered_width = 0
            else:
                self._active_key = key
        else:
            self.stream.write(line + "\n")

        self.stream.flush()
        self._last_percent[key] = percent


def emit_progress(
    callback: ProgressCallback | None,
    *,
    phase: str,
    completed: int,
    total: int,
    model: str | None = None,
    detail: str | None = None,
) -> None:
    if callback is not None:
        callback(
            ProgressEvent(
                phase=phase,
                completed=completed,
                total=total,
                model=model,
                detail=detail,
            )
        )


def progress_stride(total: int, updates: int = 100) -> int:
    """Choose a stride that limits callback overhead for large loops."""

    return max(1, total // updates)
