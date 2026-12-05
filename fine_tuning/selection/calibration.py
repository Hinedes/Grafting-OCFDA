"""G-SELECT calibration custody (Revision 4, section 6): pool, partition, n-curve draws, item identities and hashes.

An item is identified by its index in the Math17K JSON list and the SHA-256 of its canonical JSON record. The pool is
drawn from the training side of ``finetune.train()``'s own validation split (the 120 validation records are excluded
exactly as training excludes them) and is checked against the decontaminated held-out benchmarks. Every unit (pool,
six selection subsets, diagnostic set, reserve, n-curve draws, finite-difference probe batch) is persisted as item IDs
with per-item and per-unit hashes; ``materialize`` re-verifies the source file, the held-out benchmarks and every item
before returning records. Each held-out benchmark is pinned by the SHA-256 of its held-out record list as well as by
its count, and each resource is resolved as explicit argument, recorded path when it exists here, then FD default; the
identity check follows the resolution, so neither the recorded path nor a fallback is trusted on its own.

Partition arithmetic: the 1,536 pool is a 1,024-item selection side plus the 512-item diagnostic set. Six equal
disjoint selection subsets take floor(1024 / 6) = 170 items each (1,020), so 1024 mod 6 = 4 items remain. They are the
declared reserve: recorded with their hashes and used by no score, support or diagnostic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable, Mapping

from .constants import GSELECT_VAL_SET_SIZE, GSELECT_VAL_SPLIT_SEED
from ..protocol.data_integrity import DEFAULT_DATASET_DIR, DEFAULT_TRAIN_DATA, audit_overlap, normalize_instruction

CALIBRATION_FORMAT = "h01-calibration-v1"
POOL_SIZE = 1536
POOL_SEED = 20261201
SUBSETS = 6
SUBSET_SIZE = 170
DIAGNOSTIC_SIZE = 512
RESERVE_SIZE = POOL_SIZE - SUBSETS * SUBSET_SIZE - DIAGNOSTIC_SIZE  # 4 = (1536 - 512) mod 6
VAL_SET_SIZE = GSELECT_VAL_SET_SIZE  # train()'s G-SELECT validation split, which the pool must exclude
VAL_SPLIT_SEED = GSELECT_VAL_SPLIT_SEED
NCURVE_SIZES = (25, 50, 100, 200, 400)
NCURVE_DRAWS = 5
NCURVE_SEED_BASE = 20261202  # draw i (in (n, draw) order) uses NCURVE_SEED_BASE + i; declared in the manifest
FD_PROBE_SIZE = 8  # spec section 5.6 probe batch: the first 8 diagnostic items, read-only

EXPLICIT = "explicit"  # a resource location named by the caller
RECORDED = "recorded"  # the path the manifest records, when it exists here
FOUNDATION_DEFAULT = "foundation_default"  # the FD resource the manifest was recorded from
IDENTITY_SHA256 = "sha256"
IDENTITY_COUNTS_ONLY = "counts_only"  # a historical manifest: benchmark identity is its record counts alone


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record_sha256(record: Mapping[str, Any]) -> str:
    return _sha256(json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _canonical(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def unit_sha256(ids: Iterable[int], items: Mapping[str, str]) -> str:
    return _sha256(_canonical([[int(i), items[str(int(i))]] for i in ids]))


def split_indices(dataset: Any, val_set_size: int, val_split_seed: int) -> list[int]:
    """Row indices of ``dataset`` that ``finetune.train()``'s split call holds out (none when the size is 0)."""

    if val_set_size == 0:
        return []
    data = dataset.add_column("_gselect_index", list(range(len(dataset))))  # the permutation depends on length and seed
    split = data.train_test_split(test_size=val_set_size, shuffle=True, seed=val_split_seed)
    return sorted(int(i) for i in split["test"]["_gselect_index"])


def finetune_validation_indices(train_data: str, val_set_size: int = VAL_SET_SIZE,
                                val_split_seed: int = VAL_SPLIT_SEED) -> list[int]:
    """Source indices of the records ``finetune.train()`` holds out for validation (its own split call)."""

    from datasets import load_dataset

    return split_indices(load_dataset("json", data_files=train_data)["train"], val_set_size, val_split_seed)


def split_identity(indices: Iterable[int], val_set_size: int, val_split_seed: int) -> dict[str, Any]:
    """The identity of a validation split: its declared size and seed, and the hash of the held-out indices."""

    indices = sorted(int(i) for i in indices)
    return {"size": int(val_set_size), "split_seed": int(val_split_seed),
            "indices_sha256": _sha256(_canonical(indices))}


def manifest_split(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The split a calibration manifest's pool excludes, in ``split_identity`` form."""

    v = manifest["validation"]
    return {"size": v["size"], "split_seed": v["split_seed"], "indices_sha256": v["indices_sha256"]}


def build_manifest(train_data: str = DEFAULT_TRAIN_DATA, dataset_dir: str = DEFAULT_DATASET_DIR,
                   validation_indices: Iterable[int] | None = None, val_set_size: int = VAL_SET_SIZE,
                   val_split_seed: int = VAL_SPLIT_SEED) -> dict[str, Any]:
    """The split defaults to G-SELECT's declared 120/42; another protocol passes the split it declares."""

    raw = Path(train_data).read_bytes()
    records = json.loads(raw)
    if not isinstance(records, list):
        raise ValueError(f"expected a JSON list in {train_data}")
    validation = sorted(set(finetune_validation_indices(train_data, val_set_size, val_split_seed)
                            if validation_indices is None else (int(i) for i in validation_indices)))
    if len(validation) != val_set_size or (validation and (validation[0] < 0 or validation[-1] >= len(records))):
        raise ValueError(f"expected {val_set_size} validation indices within the source, got {len(validation)}")
    excluded = set(validation)
    training_side = [i for i in range(len(records)) if i not in excluded]
    if len(training_side) < POOL_SIZE:
        raise ValueError("training side is smaller than the calibration pool")

    rng = random.Random(POOL_SEED)
    pool = rng.sample(training_side, POOL_SIZE)  # draw order defines the partition
    units: dict[str, list[int]] = {"pool": sorted(pool)}
    for k in range(SUBSETS):
        units[f"subset_{k}"] = sorted(pool[k * SUBSET_SIZE:(k + 1) * SUBSET_SIZE])
    start = SUBSETS * SUBSET_SIZE
    diagnostic_draw = pool[start:start + DIAGNOSTIC_SIZE]
    units["diagnostic"] = sorted(diagnostic_draw)
    units["reserve"] = sorted(pool[start + DIAGNOSTIC_SIZE:])
    units["fd_probe"] = diagnostic_draw[:FD_PROBE_SIZE]  # draw order, not sorted: the probe batch as drawn
    ncurve_seeds = {}
    draw = 0
    for n in NCURVE_SIZES:
        for d in range(NCURVE_DRAWS):
            name = f"ncurve_n{n}_d{d}"
            ncurve_seeds[name] = NCURVE_SEED_BASE + draw
            units[name] = sorted(random.Random(ncurve_seeds[name]).sample(units["pool"], n))
            draw += 1

    items = {str(i): record_sha256(records[i]) for i in units["pool"]}
    _, heldout = audit_overlap(train_data, dataset_dir)
    heldout_instructions = {normalize_instruction(r.get("instruction", "")) for rs in heldout.values() for r in rs}
    manifest = {
        "format": CALIBRATION_FORMAT,
        "source": {"path": str(Path(train_data).resolve()), "sha256": _sha256(raw), "records": len(records)},
        "validation": {"size": int(val_set_size), "split_seed": int(val_split_seed), "indices": validation,
                       "indices_sha256": _sha256(_canonical(validation))},
        "heldout_benchmarks": {"dataset_dir": str(Path(dataset_dir).resolve()),
                               "records": {name: len(rs) for name, rs in sorted(heldout.items())},
                               "sha256": {name: _sha256(_canonical(rs)) for name, rs in sorted(heldout.items())}},
        "design": {"pool_size": POOL_SIZE, "pool_seed": POOL_SEED, "subsets": SUBSETS, "subset_size": SUBSET_SIZE,
                   "diagnostic_size": DIAGNOSTIC_SIZE, "reserve_size": RESERVE_SIZE, "ncurve_sizes": list(NCURVE_SIZES),
                   "ncurve_draws": NCURVE_DRAWS, "ncurve_seeds": ncurve_seeds, "fd_probe_size": FD_PROBE_SIZE,
                   "reserve_note": "1024 selection-side items mod 6 subsets = 4; recorded, never used"},
        "units": units,
        "items": items,
        "unit_sha256": {name: unit_sha256(ids, items) for name, ids in units.items()},
    }
    manifest["checks"] = check_manifest(manifest, heldout_instructions=heldout_instructions, records=records)
    return manifest


def check_manifest(manifest: Mapping[str, Any], *, heldout_instructions: set[str] | None = None,
                   records: list | None = None, split: tuple[int, int] | None = None) -> dict[str, Any]:
    """Section 6 / risk 9 invariants. Raises on any violation; returns the evidence summary.

    The validation record must be self-consistent; ``split`` = (size, seed), when given, is the split the caller's
    protocol declares, and the record must be that split."""

    units = manifest["units"]
    pool = set(units["pool"])
    subsets = [set(units[f"subset_{k}"]) for k in range(SUBSETS)]
    diagnostic, reserve = set(units["diagnostic"]), set(units["reserve"])
    validation = set(manifest["validation"]["indices"])
    sizes = {name: len(ids) for name, ids in units.items()}
    if len(pool) != POOL_SIZE or any(len(s) != SUBSET_SIZE for s in subsets) or len(diagnostic) != DIAGNOSTIC_SIZE \
            or len(reserve) != RESERVE_SIZE:
        raise ValueError(f"unit sizes do not match the design: {sizes}")
    for name, ids in units.items():
        if len(set(ids)) != len(ids) or not set(ids) <= pool:
            raise ValueError(f"unit {name} has duplicates or items outside the pool")
    parts = subsets + [diagnostic, reserve]
    if sum(len(p) for p in parts) != POOL_SIZE or set().union(*parts) != pool:
        raise ValueError("subsets, diagnostic and reserve do not partition the pool")
    recorded = manifest["validation"]
    if not isinstance(recorded.get("size"), int) or not isinstance(recorded.get("split_seed"), int) \
            or len(validation) != recorded["size"] or len(recorded["indices"]) != recorded["size"] \
            or recorded.get("indices_sha256") != _sha256(_canonical(recorded["indices"])):
        raise ValueError("validation split record is not self-consistent (size, seed, indices hash)")
    if split is not None and (recorded["size"], recorded["split_seed"]) != tuple(split):
        raise ValueError(f"validation split record is {recorded['size']}/{recorded['split_seed']}, "
                         f"the declared split is {split[0]}/{split[1]}")
    if pool & validation:
        raise ValueError("calibration pool intersects the training validation split")
    if not set(units["fd_probe"]) <= diagnostic:
        raise ValueError("finite-difference probe batch must come from the diagnostic set")
    for name in units:
        if name.startswith("ncurve_") and len(units[name]) != int(name.split("_n")[1].split("_")[0]):
            raise ValueError(f"n-curve unit {name} has the wrong size")
    heldout_overlap = None
    if heldout_instructions is not None and records is not None:
        heldout_overlap = sorted(i for i in pool
                                 if normalize_instruction(records[i].get("instruction", "")) in heldout_instructions)
        if heldout_overlap:
            raise ValueError(f"calibration items overlap the held-out benchmarks: {heldout_overlap[:5]}")
    for name, ids in units.items():
        if manifest["unit_sha256"][name] != unit_sha256(ids, manifest["items"]):
            raise ValueError(f"unit {name} hash mismatch")
    return {"unit_sizes": sizes, "partition_disjoint": True, "validation_overlap": 0,
            "heldout_overlap": None if heldout_overlap is None else len(heldout_overlap)}


def manifest_sha256(manifest: Mapping[str, Any]) -> str:
    return _sha256(_canonical(manifest))


def write_manifest(path: str | Path, manifest: Mapping[str, Any]) -> str:
    Path(path).write_bytes(_canonical(manifest) + b"\n")
    return manifest_sha256(manifest)


def read_manifest(path: str | Path, split: tuple[int, int] | None = None) -> dict[str, Any]:
    manifest = json.loads(Path(path).read_bytes())
    if manifest.get("format") != CALIBRATION_FORMAT:
        raise ValueError(f"unsupported calibration manifest format: {manifest.get('format')!r}")
    check_manifest(manifest, split=split)
    return manifest


def _resolve_location(resource: str, recorded: str | None, explicit: str | None, default: str) -> tuple[str, str]:
    """A resource's location and how it was chosen: the explicit argument, else the recorded path when it exists here,
    else the FD default. The caller verifies identity at the location this returns, whatever its origin."""

    if explicit:
        location, origin = str(explicit), EXPLICIT
    elif recorded and Path(str(recorded)).exists():
        location, origin = str(recorded), RECORDED
    else:
        location, origin = str(default), FOUNDATION_DEFAULT
    if not Path(location).exists():
        raise ValueError(f"{resource} location does not exist: {location} ({origin})")
    return location, origin


def _resolved_locations(manifest: Mapping[str, Any], train_data: str | None,
                        heldout_dataset_dir: str | None) -> dict[str, tuple[str, str]]:
    """The source file and the held-out benchmark directory, each with the origin of its location.

    The FD defaults are read here, not bound at import, so a machine whose resources live elsewhere can name them.
    """

    return {"source": _resolve_location("calibration source", manifest["source"]["path"], train_data,
                                        DEFAULT_TRAIN_DATA),
            "heldout_benchmarks": _resolve_location("held-out benchmarks",
                                                    manifest["heldout_benchmarks"]["dataset_dir"],
                                                    heldout_dataset_dir, DEFAULT_DATASET_DIR)}


def heldout_identity(manifest: Mapping[str, Any]) -> str:
    """How a manifest pins the held-out benchmarks: their record content, or (historical manifests) their counts."""

    return IDENTITY_SHA256 if manifest["heldout_benchmarks"].get("sha256") else IDENTITY_COUNTS_ONLY


def _verify_source(manifest: Mapping[str, Any], location: str, origin: str) -> bytes:
    raw = Path(location).read_bytes()
    if _sha256(raw) != manifest["source"]["sha256"]:
        raise ValueError(f"calibration source file does not match the manifest hash: {location} ({origin})")
    return raw


def _audit_heldout(manifest: Mapping[str, Any], source: str, location: str, origin: str) -> dict[str, list[dict]]:
    """The held-out records ``audit_overlap`` finds at ``location``, once their identity matches the manifest.

    A manifest that records benchmark hashes is held to them: content that changed without changing the counts is
    refused. A historical manifest records counts only and is checked as it was built.
    """

    recorded = manifest["heldout_benchmarks"]
    _, heldout = audit_overlap(source, location)
    hashes = recorded.get("sha256")
    if hashes:
        found = {name: _sha256(_canonical(rs)) for name, rs in heldout.items()}
        if found != dict(hashes):
            changed = sorted(name for name in set(found) | set(hashes) if found.get(name) != hashes.get(name))
            raise ValueError("held-out benchmarks differ from the ones the calibration manifest was built against: "
                             f"{changed} at {location} ({origin})")
    elif {name: len(rs) for name, rs in heldout.items()} != recorded["records"]:
        raise ValueError("held-out benchmarks differ from the ones the calibration manifest was built against: "
                         f"{location} ({origin})")
    return heldout


def calibration_resource_report(manifest: Mapping[str, Any], train_data: str | None = None,
                                heldout_dataset_dir: str | None = None) -> dict[str, dict[str, str]]:
    """Where ``materialize`` takes each resource from, and which identity check verified it there.

    Resolution is the one ``materialize`` uses, and identity is verified the same way, so a report that returns is a
    statement that the resources this machine offers are the ones the manifest records.
    """

    locations = _resolved_locations(manifest, train_data, heldout_dataset_dir)
    source, source_origin = locations["source"]
    _verify_source(manifest, source, source_origin)
    dataset_dir, dataset_origin = locations["heldout_benchmarks"]
    _audit_heldout(manifest, source, dataset_dir, dataset_origin)
    return {"source": {"location": source, "location_source": source_origin, "identity": IDENTITY_SHA256},
            "heldout_benchmarks": {"location": dataset_dir, "location_source": dataset_origin,
                                   "identity": heldout_identity(manifest)}}


def materialize(manifest: Mapping[str, Any], unit: str, train_data: str | None = None,
                heldout_dataset_dir: str | None = None) -> list[dict]:
    """Records of ``unit`` in unit order, after verifying the source file, the held-out benchmarks and every item hash.

    Each resource comes from the explicit argument, else the recorded path when it exists here, else the FD default;
    the identity check follows the resolution, so an override is never a way past it.
    """

    if unit not in manifest["units"]:
        raise KeyError(f"unknown calibration unit {unit!r}")
    if unit == "reserve":
        raise ValueError("the reserve is recorded for custody only and is never materialized")
    locations = _resolved_locations(manifest, train_data, heldout_dataset_dir)
    source, source_origin = locations["source"]
    raw = _verify_source(manifest, source, source_origin)
    recorded = manifest["validation"]
    if finetune_validation_indices(str(source), recorded["size"], recorded["split_seed"]) != sorted(recorded["indices"]):
        raise ValueError("recorded validation indices are not train()'s split of the verified source")
    records = json.loads(raw)
    dataset_dir, dataset_origin = locations["heldout_benchmarks"]
    heldout = _audit_heldout(manifest, source, dataset_dir, dataset_origin)
    heldout_instructions = {normalize_instruction(r.get("instruction", "")) for rs in heldout.values() for r in rs}
    overlap = [i for i in manifest["units"][unit]
               if normalize_instruction(records[i].get("instruction", "")) in heldout_instructions]
    if overlap:
        raise ValueError(f"calibration items overlap the held-out benchmarks: {overlap[:5]}")
    out = []
    for i in manifest["units"][unit]:
        if record_sha256(records[i]) != manifest["items"][str(i)]:
            raise ValueError(f"calibration item {i} does not match its recorded hash")
        out.append(records[i])
    if unit_sha256(manifest["units"][unit], manifest["items"]) != manifest["unit_sha256"][unit]:
        raise ValueError(f"unit {unit} hash mismatch")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the G-SELECT calibration manifest (no model, no GPU).")
    parser.add_argument("--train-data", default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--dataset-dir", default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest = build_manifest(args.train_data, args.dataset_dir)
    digest = write_manifest(args.output, manifest)
    print(json.dumps({"manifest_sha256": digest, "checks": manifest["checks"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
