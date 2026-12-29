# Benchmarking

Run from the project root and keep results in the ignored `build/` directory.
Compare median times in seconds for each workload on the same machine, keeping
dependencies, worker count and cache conditions fixed.

## Desktop

```sh
mkdir -p build
uv run tools/benchmark.py > build/desktop.json
```

Each of the three rounds starts fresh processes for the worksheet, plot
sampling and a two-worker pytest sample. The OS file cache stays warm.
Use `--only worksheet` or `--only plots` to repeat one group. Add
`--session 500` to measure 500 related edits in the same worksheet.

Peak memory sums resident sizes across the process tree in MiB, so shared
pages can count more than once.

## Browser

Build the site for each revision. Install Playwright's browsers once.

```sh
uv run python tools/build_web.py
uv run --with playwright playwright install chromium firefox
uv run --with playwright tools/benchmark_web.py build/web > build/startup.jsonl
uv run --with playwright tools/benchmark_web.py build/web --compute > build/compute.jsonl
```

Group results by browser and separate first visits from reloads. The default
run measures startup, the first calculation and recovery after an abort.

For steady-state comparisons with the desktop, use `--compute`. It runs the
same worksheet and plot checks after a warm-up calculation. Worksheet times
include the worker round trip. Plot times exclude drawing. Compare time to
the first outline and time to completion separately.
