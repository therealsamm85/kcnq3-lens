"""Entry point for the packaged desktop app (Mac .app / Windows .exe / Linux).

Starts the Streamlit server inside this process on a free local port, opens the
default browser, and stops some minutes after the last browser tab is closed.

The server must not be started as a subprocess: in a packaged app
``sys.executable`` is this launcher, so it would start itself again without end.

``--self-test`` runs a real analysis inside the package and exits with 0 or 1.
"""

from __future__ import annotations

import multiprocessing
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

HOST = "127.0.0.1"          # never reachable from the network: patient data
IDLE_EXIT_SECONDS = 600     # tolerates a reload or a short connection loss


def find_free_port() -> int:
    """Try the usual port first; if busy, find any free one."""
    for port in (8501, 8502, 8503, 8504, 8505, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((HOST, port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("No free port available")


def project_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


def open_browser_when_ready(url: str) -> None:
    for _ in range(240):
        try:
            with urllib.request.urlopen(f"{url}/_stcore/health", timeout=1):
                break
        except OSError:
            time.sleep(0.5)
    if not webbrowser.open(url, new=2):
        print(f"   Open this address in your browser: {url}", flush=True)


def exit_when_unused() -> None:
    """A double-clicked Mac app has no window, so closing the tab must end it."""
    from streamlit import runtime

    seen, idle_since = False, None
    while True:
        time.sleep(5)
        if not runtime.exists():
            continue
        if runtime.get_instance()._session_mgr.num_active_sessions():
            seen, idle_since = True, None
        elif seen:
            idle_since = idle_since or time.monotonic()
            if time.monotonic() - idle_since > IDLE_EXIT_SECONDS:
                os._exit(0)


def main() -> int:
    # Windows consoles default to a legacy code page that cannot print "→".
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.reconfigure(encoding="utf-8", errors="replace")
    root = project_root()
    sys.path.insert(0, str(root))
    # A packaged Python does not know where this computer keeps its certificates.
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())

    if "--self-test" in sys.argv:
        from scripts.self_test import run
        return run(root)

    port = find_free_port()
    url = f"http://{HOST}:{port}"
    print(f"KCNQ3-Lens is starting on {url}")
    print("It opens in your browser. Keep this window open while you use it.",
          flush=True)
    if "--no-browser" not in sys.argv:
        threading.Thread(target=open_browser_when_ready, args=(url,), daemon=True).start()
    threading.Thread(target=exit_when_unused, daemon=True).start()

    from streamlit.web import cli
    sys.argv = [
        "streamlit", "run", str(root / "app.py"),
        "--global.developmentMode=false",
        f"--server.address={HOST}", f"--server.port={port}",
        "--server.headless=true", "--server.fileWatcherType=none",
        "--browser.gatherUsageStats=false", "--client.toolbarMode=viewer",
    ]
    return cli.main() or 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
