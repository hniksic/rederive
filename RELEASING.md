# Releasing

`packaging/rederive.spec` builds the binaries and explains itself; this is the
procedure around it.

## Artifacts

Names carry no version, so that INSTALL.md's
`releases/latest/download/<name>` links keep working across releases.

| Platform | Single file | Archive | Installer |
| --- | --- | --- | --- |
| Linux x86_64 | `rederive-linux-x86_64` | `rederive-linux-x86_64.tar.gz` | - |
| macOS arm64 | `rederive-macos-arm64` | `rederive-macos-arm64.tar.gz` | - |
| Windows x86_64 | `rederive-windows-x86_64.exe` | `rederive-windows-x86_64.zip` | `rederive-setup.exe` |

Plus `install.sh`, which the Unix instructions pipe into `sh`, and
`SHA256SUMS` over everything.

The web build is the release artifact most users run: it is hosted rather than
attached, at <https://hniksic.github.io/rederive/>, and every release replaces what
is there. A release is out when that page names its version, not when the GitHub
release exists. README links to the page, so it has to name the same version the
rest of the table does.

## Procedure

Bump `__version__` in `src/rederive/__init__.py`, which is where the version is
written and where the build reads it from, commit, then tag and push:

```
git tag -a v<version> -m "Rederive <version>"
git push origin v<version>
```

The tag is annotated rather than lightweight, so that it carries a tagger, a date and
a message of its own - `git describe` considers no other kind, and the message shows
on the release page beside the generated notes.
`.github/workflows/build.yml` refuses a tag that does not match that version, then
builds on all three platforms, checks every build, compiles and test-installs the
Windows installer, and publishes the release.

`tools/release.py` does those three steps, for convenience and so that the version
and the tag cannot disagree - both come from its one argument:

```
python3 tools/release.py <version>          # bump, commit, tag
python3 tools/release.py <version> --push    # and push master and the tag
```

It refuses to run anywhere but a clean, checked-out master, and refuses a tag that
already exists. Pushing is opt-in because it is what starts the workflow; without
`--push` it prints the push command and leaves it to be run once the build below has
been done by hand, which the script cannot check for.

Once the release is up, that workflow calls `.github/workflows/web.yml`, which builds
the web build, opens it in Chromium and Firefox, and publishes it to GitHub Pages.
Last rather than beside, and that order is the point: README sends a reader to a page
that calls itself the latest release, so a build that fails on one platform must
publish neither. The page carries a wheel built from the tagged source rather than
anything the release attaches, and its link never changes.

Until that job has published, the release is not done: the binaries are up, but most
users are still on the previous version. `manifest.json` at the site's root names the
version being served.

If the web job fails after the release has been made, fixing the workflow and
re-running the job does not help: a re-run uses the workflow as it was at the tag. Fix
it on master, then run `web.yml` by hand with `publish` checked and `ref` set to the
tag, which builds the tagged source with master's workflow. That works only when the
fault is in the workflow; if it is in the tagged source, the way out is a new patch
release.

The ordinary test suite runs the smoke script against the checkout. On Unix it
drives the same terminal session as the release binaries, so a change to a prompt,
Help or a displayed answer can be caught before packaging. To run just that check
locally, use `uv run pytest -n0 tests/test_smoke.py`.

Run the build by hand on master before tagging. `build.yml` has a `workflow_dispatch`
trigger for it, it takes the same three platforms through the same checks, and it makes
no release and publishes no page - the two last jobs want a tag. What that buys is
finding out that a platform is broken while no tag exists and nothing is public, which
is the cheap end of the problem. v1.1.0 was tagged without it and macOS failed its
smoke check twice, leaving a page up for a release that was never made.

To build by hand instead - there is no cross-compilation, so this is once per
platform, from a clean checkout of the tag. On Linux, install `libxcb-cursor0` first:
a bundle carries the libraries the build machine had, and without it Qt's xcb plugin
ships incomplete and the binary opens no window on X11.

```
uv sync --frozen --group packaging
uv run --group packaging pyinstaller packaging/rederive.spec --noconfirm
uv run --group packaging pyinstaller packaging/rederive.spec --noconfirm \
    --distpath dist/tree -- --tree
uv run python packaging/smoke.py dist/rederive
uv run python packaging/smoke.py dist/tree/rederive/rederive
```

Archive `dist/tree/rederive` so the archive holds one `rederive` directory - `tar -C
dist/tree -czf rederive-<platform>.tar.gz rederive`, or a zip on Windows. On Windows
the installer is then built from the same tree, with the version read out of the
package rather than typed - it is written in one place and this is one of the two
that ask for it, the tag being the other:

```
$version = uv run python -c "import rederive; print(rederive.__version__)"
iscc /DAppVersion=$version packaging\rederive.iss
```

Attach everything to the GitHub release.

## Notes

- `--frozen` matters: the test suite ran against `uv.lock`, so ship what it tested.
- `rederive --version` reports what a bundle carries rather than what the machine has
  installed, which is the only way to tell the two apart from outside. Python, sympy,
  Qt and pyqtgraph are all on it, and the workflow holds all four against
  `.python-version` and `uv.lock`; building by hand, run it and read it. It is also
  the first thing to ask for in a bug report - which Qt a bundle carries is where a
  plot that misbehaves is answered from.
- On Windows the smoke script only checks that the bundle unpacks and says what it
  carries, there being no pty to drive the rest through. What covers the rest there is
  the workflow's installer check, which installs, runs and uninstalls.
- Nothing is signed, so macOS and Windows refuse a browser's download and SmartScreen
  warns about the installer. INSTALL.md's instructions work around that and have to
  stay in step with it. There is more of it to object to since Qt arrived - a bundle
  is several hundred libraries rather than one binary - so any signing done later is
  that much larger a job.
- The Linux binary needs glibc 2.34, which is what PySide6's wheels are built for -
  Ubuntu 22.04, Debian 12 and RHEL 9 and later. The interpreter comes from uv and
  would run on far older, so this is Qt's floor and not the build machine's.
- The macOS binary needs macOS 13, for the same reason. PySide6's wheels are
  `universal2`, so the arm64 bundle carries x86_64 code it never runs unless it is
  thinned.
- `--managed-python` and `.python-version` are what keep all three platforms on one
  interpreter. Without them uv takes whatever the machine offers, and a runner with
  its own Python installed will quietly build against that instead.
