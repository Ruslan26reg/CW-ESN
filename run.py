"""Prepare and check the archived CW-ESN research package."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
WORK = ROOT / ".cw_esn_work"
ARCHIVES = ("benchmark_data.zip", "research.zip")
RAW = "audit_ros_retuned/retuned_ros_rollout.npz"
PARTS = ("rossler_rollouts.part1", "rossler_rollouts.part2")
MANIFEST = "_compact_manifest.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest():
    with ZipFile(ROOT / "research.zip") as z:
        return json.loads(z.read(MANIFEST))


def verify_hashes(folder, records):
    for name, expected in records.items():
        path = folder / name
        if not path.is_file() or digest(path) != expected:
            raise RuntimeError(f"Missing or changed archived file: {name}")
    print(f"SHA-256 verified for {len(records)} archived files.", flush=True)


def prepare():
    m = manifest()
    if WORK.is_dir():
        if not (WORK / MANIFEST).is_file() or json.loads(
            (WORK / MANIFEST).read_text()
        ) != m:
            raise RuntimeError(f"Different or incomplete workspace: {WORK}. Move it aside and retry.")
        return WORK
    with tempfile.TemporaryDirectory(prefix=".cw_esn_unpack_", dir=ROOT) as temp:
        dest = Path(temp) / "workspace"
        dest.mkdir()
        for archive in ARCHIVES:
            with ZipFile(ROOT / archive) as z:
                for name in z.namelist():
                    if not (dest / name).resolve().is_relative_to(dest.resolve()):
                        raise RuntimeError(f"Unsafe archive member: {name}")
                z.extractall(dest)
        for name, source in m["root_sources"].items():
            dst = dest / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / source, dst)
        for name, source in m["aliases"].items():
            dst = dest / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dest / source, dst)
        raw = dest / RAW
        raw.parent.mkdir(parents=True, exist_ok=True)
        with raw.open("wb") as out:
            for part in PARTS:
                with (ROOT / part).open("rb") as src:
                    shutil.copyfileobj(src, out)
        verify_hashes(dest, m["sha256"])
        dest.rename(WORK)
    print(f"Prepared local workspace: {WORK}", flush=True)
    return WORK


def run_script(folder, script):
    env = os.environ.copy()
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[var] = "1"
    subprocess.run([sys.executable, str(folder / script)], cwd=folder, env=env, check=True)


def verify_rossler(folder):
    import numpy as np
    p = folder / "audit_ros_retuned"
    old = json.loads((p / "archived_ros_baseline.json").read_text())
    selected = json.loads((p / "retuned_ros_selection.json").read_text())
    res = json.loads((p / "retuned_ros_results.json").read_text())
    if digest(p / "retuned_ros_selection.json") != res["selection_sha256"]:
        raise RuntimeError("Rössler selection lock mismatch")
    with np.load(folder / RAW, allow_pickle=False) as data, np.load(
        p / "retuned_ros_weights.npz", allow_pickle=False
    ) as w:
        grid = data["grid"]
        xx = data["observed"][-500:, :, 0]
        if len(grid) != 201 or not np.array_equal(grid, res["grid"]):
            raise RuntimeError("Rössler grid mismatch")
        if not np.array_equal(data["weights"], w["W"]):
            raise RuntimeError("Rössler readout weights mismatch")
        if not (np.isfinite(xx).all() and np.array_equal(data["mu"], w["mu"]) and np.array_equal(data["sd"], w["sd"])):
            raise RuntimeError("Rössler rollout integrity error")
        late = np.ptp(xx, axis=0) <= 1e-6 * np.maximum(1, np.max(np.abs(xx), axis=0))
        if not np.array_equal(grid[late], res["late_collapse_parameters"]):
            raise RuntimeError("Rössler collapse diagnostics mismatch")
    print(f"Rössler: original ridge {old['configuration']['beta']}; "
          f"retuned ridge {selected['selected']['beta']}; "
          f"sustained oscillation at {sum(~late)}/{len(grid)} points; "
          f"late collapse at {grid[late].tolist()}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="check",
                        choices=("prepare", "check", "smoke", "verify", "rossler"))
    args = parser.parse_args()
    folder = prepare()
    if args.command in ("verify", "check"):
        verify_hashes(folder, manifest()["sha256"])
        run_script(folder, "scripts/verify_results.py")
        verify_rossler(folder)
    if args.command in ("check", "smoke"):
        run_script(folder, "scripts/smoke_test.py")
    if args.command == "rossler":
        target = Path(tempfile.mkdtemp(prefix="rossler_rerun_", dir=folder))
        for name in ("retune_ros.py", "archived_ros_baseline.json", "reservoirs.py", "stable_ridge.py", "systems.py"):
            shutil.copyfile(folder / "audit_ros_retuned" / name, target / name)
        print(f"New Rössler run (may take several minutes): {target}", flush=True)
        run_script(target, "retune_ros.py")


if __name__ == "__main__":
    main()
