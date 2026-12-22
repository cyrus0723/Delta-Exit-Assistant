"""Schedule and cancel the blocking-mode countdown through Windows."""
from __future__ import annotations

import os
import subprocess
import threading
from math import ceil
from pathlib import Path
from time import monotonic


SHUTDOWN_DELAY_SECONDS = 5 * 60


class ShutdownCountdown:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._scheduled_this_session = False
        self._deadline: float | None = None

    def start_session(self) -> None:
        with self._lock:
            self._scheduled_this_session = False

    def _active_deadline(self) -> float | None:
        if self._deadline is not None and monotonic() >= self._deadline:
            self._deadline = None
        return self._deadline

    def remaining_seconds(self, deadline: float | None = None) -> int | None:
        with self._lock:
            active = self._active_deadline()
            if active is None or (deadline is not None and active != deadline):
                return None
            return max(0, ceil(active - monotonic()))

    def schedule(self) -> float | None:
        with self._lock:
            if self._scheduled_this_session or self._active_deadline() is not None:
                return None
            started_at = monotonic()
            self._run_windows_command(
                "/s", "/t", str(SHUTDOWN_DELAY_SECONDS),
                "/c", "三角洲下机助手：电脑将在 5 分钟后自动关机，请保存文件。",
            )
            self._deadline = started_at + SHUTDOWN_DELAY_SECONDS
            self._scheduled_this_session = True
            return self._deadline

    def cancel(self, deadline: float | None = None) -> bool:
        with self._lock:
            active = self._active_deadline()
            if active is None or (deadline is not None and active != deadline):
                return False
            try:
                self._run_windows_command("/a")
            except subprocess.CalledProcessError as exc:
                if exc.returncode != 1116:  # ERROR_NO_SHUTDOWN_IN_PROGRESS
                    raise
            self._deadline = None
            return True

    @staticmethod
    def _run_windows_command(*arguments: str) -> None:
        system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        subprocess.run(
            [str(system_root / "System32" / "shutdown.exe"), *arguments],
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
