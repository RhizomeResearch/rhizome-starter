"""Build and test the four-library stack in a starter checkout."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
LIBRARIES = ("xylax", "lignax", "meristax", "auxinax")
WHEELS = ROOT / ".wheels"
PYPI = "https://pypi.org/simple"


def uv(*args):
    subprocess.run(["uv", *args], cwd=ROOT, check=True)


def validate(value, pattern, label):
    if not re.fullmatch(pattern, value):
        raise ValueError(f"Invalid {label}")
    return value


def fetch(slug, path, *, artifact=False):
    if slug not in LIBRARIES:
        raise ValueError("Unknown library")
    url = f"https://gitlab.com/api/v4/projects/rhizome-labs%2Fpublic%2F{slug}/{path}"
    request = Request(url)
    if artifact:
        # GitLab may redirect artifact requests to object storage.
        request.add_unredirected_header("JOB-TOKEN", os.environ["CI_JOB_TOKEN"])
    return urlopen(request, timeout=120)


def build(source, slug, directory):
    uv("build", "--no-sources", "--wheel", "--out-dir", directory, source)
    (wheel,) = directory.glob(f"{slug}-*.whl")
    return wheel


def manifest_pins(path):
    projects = json.loads(path.read_text())["projects"]
    entries = [p for p in projects if p["slug"] in LIBRARIES]
    if sorted(p["slug"] for p in entries) != sorted(LIBRARIES):
        raise ValueError("Manifest must pin each library exactly once")
    return {
        p["slug"]: validate(p["commit_sha"], r"[0-9a-f]{40}", "commit") for p in entries
    }


def training_pins():
    """Keep coordinated pre-release checks on the same pair of training APIs."""
    pins = {}
    for slug in ("meristax", "auxinax"):
        ref = os.getenv(f"{slug.upper()}_REF")
        if ref and ref != "main":
            pins[slug] = validate(ref, r"[0-9a-f]{40}", f"{slug} commit")
    return pins


def from_main(slug, directory, commit):
    if commit is None:
        with fetch(slug, "repository/commits/main") as response:
            commit = validate(json.load(response)["id"], r"[0-9a-f]{40}", "commit")
    archive = directory / f"{slug}-{commit}.tar.gz"
    print(f"Building {slug} at {commit}", flush=True)
    with (
        fetch(slug, f"repository/archive.tar.gz?sha={commit}") as response,
        archive.open("wb") as target,
    ):
        shutil.copyfileobj(response, target)
    return build(archive, slug, directory), commit


def extract_candidate(archive, directory, slug, job, commit, digest):
    (metadata,) = [p for p in archive.namelist() if p == "dist/verified.env"]
    fields = dict(
        line.split("=", 1) for line in archive.read(metadata).decode().splitlines()
    )
    if (
        fields["UPSTREAM_JOB_ID"],
        fields["UPSTREAM_COMMIT"],
        fields["WHEEL_SHA256"],
    ) != (job, commit, digest):
        raise ValueError(
            "Candidate job, commit or SHA-256 does not match the upstream release check"
        )
    (member,) = [p for p in archive.namelist() if p.endswith(".whl")]
    validate(member, rf"dist/{slug}-[a-zA-Z0-9_.+-]+\.whl", "wheel name")
    payload = archive.read(member)
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Candidate wheel SHA-256 mismatch")
    wheel = directory / Path(member).name
    wheel.write_bytes(payload)
    return wheel


def candidate(slug, directory):
    job = validate(os.environ["CANDIDATE_JOB"], r"[1-9][0-9]*", "job ID")
    commit = validate(os.environ["CANDIDATE_COMMIT"], r"[0-9a-f]{40}", "commit")
    digest = validate(os.environ["CANDIDATE_SHA256"], r"[0-9a-f]{64}", "SHA-256")
    with (
        fetch(slug, f"jobs/{job}/artifacts", artifact=True) as response,
        tempfile.TemporaryFile() as temp,
    ):
        shutil.copyfileobj(response, temp)
        with zipfile.ZipFile(temp) as archive:
            wheel = extract_candidate(archive, directory, slug, job, commit, digest)
    return wheel, commit


def prepare(mode, pins):
    upstream = None
    if mode == "candidate":
        upstream = os.environ["CANDIDATE_LIBRARY"]
        if upstream not in LIBRARIES:
            raise ValueError("Unknown candidate library")
    WHEELS.mkdir(exist_ok=True)
    records = {}
    wheels = []
    with tempfile.TemporaryDirectory() as work:
        for slug in LIBRARIES:
            if mode == "local":
                source = ROOT.parent / slug
                if not (source / "pyproject.toml").is_file():
                    raise SystemExit(f"Missing sibling checkout {source}")
                wheel, commit = build(source, slug, Path(work)), None
            elif slug == upstream:
                wheel, commit = candidate(slug, Path(work))
            else:
                wheel, commit = from_main(slug, Path(work), pins.get(slug))
            records[slug] = {
                "commit": commit,
                "wheel": wheel.name,
                "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
            }
            wheels.append(Path(shutil.copyfile(wheel, WHEELS / wheel.name)))
    (WHEELS / "qualification.json").write_text(json.dumps(records, indent=2) + "\n")
    return wheels


def released(lock):
    packages = tomllib.loads(lock.read_text())["package"]
    return {p["name"] for p in packages if p["name"] in LIBRARIES} == set(
        LIBRARIES
    ) and all(
        p["source"] == {"registry": PYPI}
        and bool(p.get("wheels"))
        and all(
            re.fullmatch(r"sha256:[0-9a-f]{64}", w.get("hash", "")) for w in p["wheels"]
        )
        for p in packages
        if p["name"] in LIBRARIES
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["default", "local", "main", "candidate", "locked", "latest"]
    )
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Build the exact library revisions in a portal manifest.",
    )
    args = parser.parse_args()
    mode = args.mode
    if args.build_only and mode != "local":
        parser.error("--build-only requires local")
    if args.manifest and mode != "main":
        parser.error("--manifest requires main")
    if os.getenv("CI"):
        os.environ.pop("UV_PROJECT_ENVIRONMENT", None)
        os.environ.pop("VIRTUAL_ENV", None)
    environment = os.getenv("UV_PROJECT_ENVIRONMENT", ".venv")
    lock = ROOT / "uv.lock"
    if mode == "default":
        mode = "locked" if released(lock) else "main"
    if mode == "latest":
        uv("lock", "--upgrade", "--default-index", PYPI)
    if mode in {"locked", "latest"}:
        if not released(lock):
            raise SystemExit(
                "Release requires all four PyPI wheels in uv.lock. Review the scheduled latest lock artifact first."
            )
        uv("sync", "--locked", "--python", sys.executable)
    else:
        pins = {}
        if args.manifest:
            pins = manifest_pins(args.manifest)
        elif args.mode in {"candidate", "default"}:
            pins = training_pins()
        wheels = prepare(mode, pins)
        if args.build_only:
            return
        if mode == "local" and not released(lock):
            uv(
                "sync",
                "--locked",
                "--find-links",
                ".wheels",
                "--python",
                sys.executable,
                *(arg for slug in LIBRARIES for arg in ("--reinstall-package", slug)),
            )
        else:
            # Candidate versions and dependency constraints can differ from the release lock.
            uv(
                "venv",
                "--clear" if os.getenv("CI") else "--allow-existing",
                "--python",
                sys.executable,
                environment,
            )
            uv(
                "pip",
                "install",
                "--python",
                environment,
                "-e",
                ".",
                "--group",
                "dev",
                *wheels,
            )
    uv("pip", "check", "--python", environment)
    uv("run", "--no-sync", "--python", environment, "python", "-m", "pytest", "-q")


if __name__ == "__main__":
    os.environ["JAX_PLATFORMS"] = "cpu"
    main()
