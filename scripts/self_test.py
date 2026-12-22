"""Check a packaged build from the inside: ``KCNQ3-Lens --self-test``.

A package can build without errors and still miss a model, a data file or a
library. This runs the real path once on an invented recording.
"""

from __future__ import annotations

import os
import ssl
import sys
import tempfile
import traceback
from pathlib import Path


def _write_edf(path: Path) -> None:
    import edfio
    import numpy as np

    names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
             "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
    fs, seconds = 200, 1200
    t = np.arange(fs * seconds) / fs
    rng = np.random.default_rng(0)
    signals = []
    for name in names:
        x = 8 * rng.standard_normal(t.size) + 40 * np.sin(2 * np.pi * 1.2 * t)
        if name in ("C3", "P3", "Cz", "Pz"):
            for start in range(fs, t.size - fs, 5 * fs):
                x[start:start + 14] += 150 * np.hanning(14)
        signals.append(edfio.EdfSignal(x, fs, label=f"EEG {name}", physical_dimension="uV",
                                       physical_range=(-1000, 1000)))
    edfio.Edf(signals).write(path)


def run(root: Path) -> int:
    failed = 0

    def step(name, fn):
        nonlocal failed
        try:
            detail = fn()
            print(f"OK    {name}{f': {detail}' if detail else ''}", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL  {name}\n{traceback.format_exc()}", flush=True)

    tmp = Path(tempfile.mkdtemp())
    os.environ["KCNQ3_LENS_DATA"] = str(tmp / "store")
    state: dict = {}

    def analyse():
        from src.readers import load_eeg
        from src.runner import run_all_analyses
        _write_edf(tmp / "invented.edf")
        rec = load_eeg(tmp / "invented.edf")
        state["f"] = f = run_all_analyses(rec, 0, rec.n_epochs, list(range(4)), age_years=8)
        assert not f.get("errors"), f["errors"]
        assert f["morphology"]["n_events"] > 0, "no spikes found"
        return f"{len(f)} sections, {f['morphology']['n_events']} events"

    def sleep_model():
        from src.analyses.sleep_stages import compute_sleep_stages
        from src.readers import load_eeg
        method = compute_sleep_stages(load_eeg(tmp / "invented.edf")).method
        assert method == "yasa", f"fell back to {method}"
        return method

    def reports():
        from src.reports.pdf import build_doctor_pdf, build_parent_pdf
        sizes = [len(b(state["f"], age_years=8)) for b in (build_doctor_pdf, build_parent_pdf)]
        assert min(sizes) > 2000, sizes
        return f"{sizes} bytes"

    def scalp_map():
        from src.utils.plots import plot_topomap
        channels = state["f"]["topography"]["all_channels"]
        assert plot_topomap([c["name"] for c in channels],
                            [c["median"] for c in channels]) is not None

    def history():
        from src.longitudinal.storage import StoredEntry, load_all_entries, save_entry
        save_entry(StoredEntry(recording_date="2030-01-01", label="x", findings=state["f"]))
        assert len(load_all_entries()) == 1

    def screens():
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(root / "app.py"), default_timeout=120).run()
        assert not at.exception, at.exception
        modes = ("quickstart", "single", "compare", "longitudinal",
                 "longitudinal_compare", "contribute")
        for mode in modes:
            at.sidebar.radio[0].set_value(mode).run()
            assert not at.exception, (mode, at.exception)
        return f"{len(modes)} modes"

    def providers():
        import anthropic, google.generativeai, openai  # noqa: E401,F401

    def certificates():
        assert ssl.create_default_context().cert_store_stats()["x509_ca"] > 50

    for name, fn in (("analysis of a recording", analyse), ("sleep model", sleep_model),
                     ("PDF reports", reports), ("scalp map", scalp_map),
                     ("history", history), ("all screens", screens),
                     ("AI libraries", providers), ("certificates", certificates)):
        step(name, fn)
    from src import __version__
    print(f"KCNQ3-Lens {__version__}: {'FAILED' if failed else 'self-test passed'}"
          f" ({sys.platform})", flush=True)
    return 1 if failed else 0
