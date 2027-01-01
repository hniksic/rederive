# Benchmarking

Run from the project root and keep results in the ignored `build/` directory.
Both scripts run one round by default. Compare times in seconds for each
calculation on the same machine, keeping dependencies and cache conditions
fixed. Each timed calculation checks the answer text. There are no timing
thresholds.

## Desktop

```sh
mkdir -p build
uv run tools/benchmark.py > build/desktop.json
```

All four groups are self-contained and run by default. Pass one or more
group names to `--only` to select a subset.
Each group starts in a fresh process without flushing the OS file cache.
Use `--rounds N` to collect multiple rounds and their medians.

- `worksheet` times individual requests after a warm-up calculation, including
  parsing, the worker round trip and rendering the answer in the session.
  Examples from Derive demos and Derive User Group newsletters appear
  alongside Taylor expansions, determinants, eigenvalues and iteration.
- `numeric` uses the same timing boundaries for slow requests that spend
  appreciable time in mpmath. Examples include Bessel functions, Carlson
  elliptic integrals, oscillatory quadrature and an infinite sum of integrals.
  Before adding a case, time a single request with stock mpmath and profile
  the worker to see how much of the delay comes from numerical evaluation.
  Keep fast numerical edge cases in the test suite.
- `demos` times calculations adapted from contributed worksheets and scripts,
  including tensor transformations, grouping curvature components and
  gradient descent. Each case starts in a fresh worksheet. The benchmark
  enters its definitions before timing the request that evaluates them.
- `plots` measures curve construction and adaptive sampling on the first
  view, a pan and a zoom. Compare time to the first outline and time to
  completion separately. Both start at the beginning of sampling and
  exclude drawing.

For changes to numerical evaluation, run

```sh
uv run tools/benchmark.py --only numeric --rounds 5 > build/numeric.json
```

Compare `numeric_total` and individual cases in `median_seconds_or_MiB`.
The total is the sum of request times in each round, with setup excluded.
Check the individual rounds for variation. Add `plots` after `numeric` to
include pointwise evaluation of polylogarithms in a separate group.

Peak memory sums resident sizes across the process tree in MiB, so shared
pages can count more than once. It includes setup.

## Browser

Build the site for each revision. Install Playwright's browsers once.

```sh
uv run python tools/build_web.py
uv run --with playwright playwright install chromium firefox
uv run --with playwright tools/benchmark_web.py build/web --compute > build/compute.jsonl
uv run --with playwright tools/benchmark_web.py build/web > build/startup.jsonl
```

Use `--compute` for the same worksheet, numeric, demo and plot checks as on
the desktop.
The worksheet uses the page's worker and the sampling runs inside it.
For multiple rounds, pass the count after the site directory.
The separate run without `--compute` measures startup, the first calculation,
plot responsiveness and recovery after an abort. Group results by browser
and separate first visits from reloads.
