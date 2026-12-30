# Pre-existing work disclosure

The hackathon brief asks every team: **"Tell us what you built before 15 December."**
This is the honest, auditable answer for this repository.

## Timeline

| When | What | Where it lives here |
|---|---|---|
| Before 15 Dec 2026 | **Nothing.** No code, data or document in this repository existed before 15 December 2026. | — |
| 29–30 Dec 2026 | **Engine, data and TrajectDB integration, built for Future AGI Hacks** | `normalize.py`, `signals.py`, `rules.py`, `detector.py` (engine 0.2.0 + the 0.1.0 baseline in git history), `trajectdb_store.py`, `evaluation.py`, `report.py`, `cli.py`, `futureagi_bridge.py`, `scripts/`, `tests/`, `data/benchmark/` (111 synthetic runs), `data/stress/` (48 runs), `examples/`, `docs/`. |
| 31 Dec 2026 | **Text-cue helper written from scratch** | `text_cues.py` — the instruction-cue finder called by `signals.injection_cues()`: override phrases (`CUE-OVR`), role switch / prompt probe / agent address (`CUE-ROLE`), HTML-comment directives (`CUE-HID`), invisible-character obfuscation (`CUE-ZW`), exfiltration asks (`CUE-EXF`). |

## Pre-existing code reused: none

* **0 files, 0 lines** of code from any earlier project are included in this repository. No third-party source is bundled here and nothing is copied.
* The detector, CLI and text-cue helper are **pure Python standard library** — the repository contains no third-party source code.
* TrajectDB (Apache-2.0) is used only as an external database through its official `trajectdb` Python SDK, and pytest is a development tool. Neither is bundled here.
* Local git history records the development order: the 0.1.0 baseline engine (first commit), the 0.2.0 engine (second commit), and the from-scratch `text_cues.py` helper (31 Dec 2026 commit).

## What was NOT built and is left as follow-up

* No Future AGI platform account was created and no hosted trace/eval screenshot was captured in this environment (needs the user's free account — see the submission package's `NEXT_STEPS_FOR_USER_KO.md`).
* The optional Future AGI hooks (TraceAI span export, Agent Learning Kit faithfulness) are written and unit-tested with an injected fake provider/logger, but have not been exercised against the live Future AGI backend.
* No public GitHub repository was pushed and no demo video was recorded in this environment.
