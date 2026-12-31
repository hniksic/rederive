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

Most users run the [web build](https://hniksic.github.io/rederive/). It carries a
wheel built from the tagged source and ships independently of the downloads.
The browser's SymPy wheel is cross-compiled from the same Git revision in
`uv.lock` as the native builds. The web workflow caches it together with the
locked mpmath wheel. Neither needs a separate release.
The site's [manifest](https://hniksic.github.io/rederive/manifest.json) names the
version being served.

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

## Publication and retries

Pushing a tag starts `.github/workflows/build.yml`. Once the tag matches the
version in the package, two jobs can start.

- `web.yml` builds the site, opens it in Chromium and Firefox, then publishes
  to GitHub Pages if the browser tests pass.
- **Prepare downloads** creates a public GitHub release for the tag. Linux, macOS
  and Windows each run the suite, build and check their binaries, test installation
  and attach their own files as soon as they pass.

GitHub's Latest badge controls all the `latest/download` links at once. Leave it
on the last complete set while a platform is pending or broken. Once all three
succeed, **Complete downloads** attaches `install.sh` and `SHA256SUMS` and advances
Latest. The checksums use the digests of the files GitHub actually serves,
including files uploaded by earlier attempts. Keep release immutability disabled
so a published release can accept more files.

A failed job leaves the run red even if other platforms shipped. Enable Actions
email or web notifications in [notification settings](https://github.com/settings/notifications)
to hear about failures on runs you trigger. In the Actions tab, rerun the affected
job or choose **Re-run failed jobs**. GitHub reruns dependent jobs too. A platform
retry fills in missing downloads and leaves completed uploads alone. A late retry
can finish an older release without moving Latest or Pages back.

A rerun uses the workflow at the tag. If the web workflow itself needs a fix,
apply it on master. You can then use master's workflow to publish the tagged
source by substituting the tag for `v2.6.3` below.

```
gh workflow run web.yml --ref master -f publish=true -f ref=v2.6.3
```

A fault in the tagged source calls for a new patch release.

## Local checks and manual builds

Run `build.yml` by hand on master before tagging. This checks all three native
platforms and saves the binaries as Actions artifacts. It creates no GitHub
release and publishes no page.

To build by hand instead - there is no cross-compilation, so this is once per
platform, from a clean checkout of the tag. Install the [native build
prerequisites](INSTALL.md#running-from-source). On Linux install `libxcb-cursor0` too:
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

On all three platforms the smoke script checks the command line and version,
then runs the binary's private `--self-test`. It loads the Help topics and PDF
font, checks computations from the engine worker and starts the app headlessly
to load the stylesheet. It doesn't drive a terminal or check what it displays.

On Linux add `--check-python` to both smoke commands. This opens an offscreen
plot, compares both the engine and plot host executables byte for byte with
the build interpreter and checks that neither maps a shared libpython.
The launcher uses PyInstaller's shared library. Spawned children run uv's
optimized executable and import from the same package as the launcher.

Archive `dist/tree/rederive` so the archive holds one `rederive` directory - `tar -C
dist/tree -czf rederive-<platform>.tar.gz rederive`, or a zip on Windows. On Windows
the installer is then built from the same tree, with the version read out of the
package rather than typed - it is written in one place and this is one of the two
that ask for it, the tag being the other:

```
$version = uv run python -c "import rederive; print(rederive.__version__)"
iscc /DAppVersion=$version packaging\rederive.iss
```

Attach each platform's checked files to the release for the tag. Once the set is
complete, attach `install.sh` and `SHA256SUMS` before marking the release Latest.

## Notes

- `--frozen` matters: the test suite ran against `uv.lock`, so ship what it tested.
- `rederive --version` reports what a bundle carries rather than what the machine has
  installed, which is the only way to tell the two apart from outside. Python, sympy,
  Qt and pyqtgraph are all on it, and the workflow holds all four against
  `.python-version` and `uv.lock`; building by hand, run it and read it. It is also
  the first thing to ask for in a bug report - which Qt a bundle carries is where a
  plot that misbehaves is answered from.
- Nothing is signed, so macOS and Windows refuse a browser's download and SmartScreen
  warns about the installer. INSTALL.md's instructions work around that and have to
  stay in step with it. There is more of it to object to since Qt arrived - a bundle
  is several hundred libraries rather than one binary - so any signing done later is
  that much larger a job.
- The Linux binary needs glibc 2.34, which is what PySide6's wheels are built for -
  Ubuntu 22.04, Debian 12 and RHEL 9 and later. The interpreter comes from uv and
  would run on far older, so this is Qt's floor and not the build machine's.
- The macOS binary needs macOS 14, for the same reason. PySide6's wheels are
  `universal2`, so the arm64 bundle carries x86_64 code it never runs unless it is
  thinned.
- `--managed-python` and `.python-version` are what keep all three platforms on one
  interpreter. Without them uv takes whatever the machine offers, and a runner with
  its own Python installed will quietly build against that instead.
