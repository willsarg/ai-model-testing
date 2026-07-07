# Third-Party Notices

This project uses and adapts third-party software. Their licenses and required
notices are reproduced/referenced below.

## LiveBench

- **Project:** LiveBench — https://github.com/livebench/livebench
- **License:** Apache License, Version 2.0 (`SPDX: Apache-2.0`).
  Full text: https://www.apache.org/licenses/LICENSE-2.0
- **Copyright:** © the LiveBench authors. LiveBench's `LICENSE` derives from
  [FastChat](https://github.com/lm-sys/FastChat) (Apache-2.0).

### How this project uses LiveBench

- **As a dependency (not redistributed).** `benchmarks/2026-07-05/livebench_benchmark.py`
  imports LiveBench's `process_results` scoring functions at runtime. LiveBench is
  installed separately from a local clone (`uv pip install -e /path/to/LiveBench`)
  and is **not** vendored into or redistributed by this repository.
- **Adapted code (derivative work).** Per Apache-2.0 §4, changes are stated:
  `livebench_benchmark.py` reimplements LiveBench's
  `gen_ground_truth_judgment.play_a_match_gt` scoring dispatch against this repo's
  row format, and copies its LaTeX-equivalence tie-breaker prompt. **Changes made:**
  the coding branch is removed, and the `AMPS_Hard` tie-breaker is rerouted from a
  direct OpenAI call through this repo's OpenRouter client.

### Not used

- LiveBench's **coding** evaluation (which bundles **LiveCodeBench**, MIT ©2024
  LiveCodeBench, and requires Docker) is **deliberately not imported or used** by
  this project. No LiveCodeBench code is incorporated, so its MIT terms impose no
  obligation here.
