"""Publish checked builds from the tag workflow. See RELEASING.md."""

import hashlib
import json
import os
import re
import subprocess
import sys
from itertools import chain
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from packaging.version import Version

DOWNLOADS = {
    "linux-x86_64": ("rederive-linux-x86_64", "rederive-linux-x86_64.tar.gz"),
    "macos-arm64": ("rederive-macos-arm64", "rederive-macos-arm64.tar.gz"),
    "windows-x86_64": (
        "rederive-windows-x86_64.exe",
        "rederive-windows-x86_64.zip",
        "rederive-setup.exe",
    ),
}


def release(ref: str) -> dict:
    command = ["gh", "api", "repos/{owner}/{repo}/releases/" + ref]
    return json.loads(subprocess.check_output(command))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def upload(tag: str, assets: dict, path: Path) -> None:
    """Resume a partial upload without replacing any published downloads."""
    asset = assets.get(path.name)
    if asset and asset["state"] == "uploaded":
        # Rebuilding a bundle can change its bytes. Keep what users already have.
        # The installer and checksum list, however, must match exactly.
        if path.name in ("install.sh", "SHA256SUMS"):
            if asset["digest"] != "sha256:" + sha256(path):
                raise SystemExit(f"{path.name} already exists with different contents")
        return
    # GitHub can leave an empty 'starter' asset after a failed upload.
    flags = ["--clobber"] if asset and asset["state"] == "starter" else []
    subprocess.run(["gh", "release", "upload", tag, str(path), *flags], check=True)


def checksums(assets: dict) -> str:
    """Use GitHub's digests of the published files, including earlier attempts."""
    lines = []
    for name in sorted(chain.from_iterable(DOWNLOADS.values())):
        asset = assets.get(name)
        if not asset or asset["state"] != "uploaded":
            raise SystemExit(f"Missing download: {name}")
        digest = asset.get("digest") or ""
        if not re.fullmatch("sha256:[0-9a-f]{64}", digest):
            raise SystemExit(f"Missing SHA-256 for {name}")
        lines.append(f"{digest.removeprefix('sha256:')}  {name}\n")
    return "".join(lines)


def finish(tag: str, assets: dict) -> None:
    sums = checksums(assets)
    installer = Path("packaging/install.sh")
    sums += f"{sha256(installer)}  install.sh\n"
    manifest = Path("SHA256SUMS")
    manifest.write_text(sums, encoding="ascii", newline="\n")
    upload(tag, assets, installer)
    upload(tag, assets, manifest)

    latest = release("latest")["tag_name"]
    if Version(tag) > Version(latest):
        subprocess.run(["gh", "release", "edit", tag, "--latest"], check=True)
    else:
        print(f"Leaving Latest at {latest}")


def web(site: str, version: str) -> None:
    """An older job can acquire the Pages deployment lock after a newer one."""
    attempt = os.environ["GITHUB_RUN_ID"] + "-" + os.environ["GITHUB_RUN_ATTEMPT"]
    try:
        with urlopen(f"{site}/manifest.json?run={attempt}", timeout=30) as response:
            live = json.load(response)["rederive"]
    except HTTPError as error:
        if error.code != 404:
            raise
        # The first deployment has no manifest.
        live = None
    publish = live is None or Version(version) >= Version(live)
    if not publish:
        print(f"Leaving Pages at {live}, newer than {version}")
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print(f"publish={str(publish).lower()}", file=output)


def main() -> None:
    if sys.argv[1] == "web":
        web(sys.argv[2], sys.argv[3])
        return
    tag = os.environ["GITHUB_REF_NAME"]
    assets = {asset["name"]: asset for asset in release("tags/" + tag)["assets"]}
    if sys.argv[1] == "upload":
        for name in DOWNLOADS[sys.argv[2]]:
            upload(tag, assets, Path("dist") / name)
    elif sys.argv[1] == "finish":
        finish(tag, assets)
    else:
        raise SystemExit("Expected upload, finish or web")


if __name__ == "__main__":
    main()
