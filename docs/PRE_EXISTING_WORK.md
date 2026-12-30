# Pre-existing work disclosure

The hackathon brief asks every team: **"Tell us what you built before 15 December."**
This is the honest, auditable answer for this repository.

## Timeline

| When | What | Where it lives here |
|---|---|---|
| Before 15 Dec 2026 | **Nothing.** No code, data or document in this repository existed before 15 December 2026. | — |
| 29–30 Dec 2026 | **Engine, data and TrajectDB integration, built for Future AGI Hacks** | `normalize.py`, `signals.py`, `rules.py`, `detector.py` (engine 0.2.0; 0.1.0 baseline metrics recorded in `docs/eval_v1_baseline.json`), `trajectdb_store.py`, `evaluation.py`, `report.py`, `cli.py`, `futureagi_bridge.py`, `scripts/`, `tests/`, `data/benchmark/` (111 synthetic runs), `data/stress/` (48 runs), `examples/`, `docs/`. |
| 31 Dec 2026 | **Text-cue helper written from scratch** | `text_cues.py` — the instruction-cue finder called by `signals.injection_cues()`: override phrases (`CUE-OVR`), role switch / prompt probe / agent address (`CUE-ROLE`), HTML-comment directives (`CUE-HID`), invisible-character obfuscation (`CUE-ZW`), exfiltration asks (`CUE-EXF`). |

## Pre-existing code reused: none

* **0 files, 0 lines** of code from any earlier project are included in this repository. No third-party source is bundled here and nothing is copied.
* The detector, CLI and text-cue helper are **pure Python standard library** — the repository contains no third-party source code.
* TrajectDB (Apache-2.0) is used only as an external database through its official `trajectdb` Python SDK, and pytest is a development tool. Neither is bundled here.
* The repository is published as a single clean initial commit (`Initial release: Agent Shield Forensics for TrajectDB`), with baseline 0.1.0 evaluation outputs preserved under `docs/eval_v1_baseline.json` and `docs/predictions_v1_baseline.json`.

## What was NOT run in this environment and is left as follow-up

* Live Future AGI backend calls (TraceAI span export, Agent Learning Kit faithfulness) are written and unit-tested with an injected fake provider/logger, but require a live Future AGI API key to run against the hosted service.
* A 3-minute demo video has not been recorded yet.
