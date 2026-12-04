"""G-SELECT Gate 0 apparatus: the measurement plan, its execution, and the Gate 0 metrics and verdict (Revision 4).

Gate 0 is not a test of the hypothesis (section 13): it fails only for implementation failure or an unusable
measurement (non-finite values, non-determinism, shape/index errors, degenerate scores, the section 5 finite-difference
reference). Ranking churn, n-curve and cross-half transfer are reported, not gated.

Without ``--execute`` this prints the plan (every command, in order). With it, steps run sequentially; a step whose
output manifest exists is not rerun, and every output is hashed into ``gate0_run.json``. ``--metrics`` computes the
metrics and verdict from the outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping

import torch

from ..selection.calibration import NCURVE_DRAWS, NCURVE_SIZES, SUBSETS
from ..graft.h01_support import read_support

RANDOM_SEEDS = tuple(range(7001, 7001 + SUBSETS))  # section 7.2: R_B = 6 random supports, seeds 7001..7006
ETA = 5e-4  # D10: frozen B1 learning rate as the cross-half reference step
MODEL_ID = "meta-llama/Llama-3.2-1B"
MODEL_REVISION = "5d853ed7d16ac794afa8f5c9c7f59f4e9c950954"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(root: str | Path, *, model: str = MODEL_ID, revision: str = MODEL_REVISION,
         python: str = sys.executable) -> list[dict[str, Any]]:
    root = Path(root)
    cal = root / "calibration.json"
    common = ["--model", model, "--revision", revision, "--calibration-manifest", str(cal)]
    steps: list[dict[str, Any]] = [{"name": "calibration", "device": "cpu", "output": str(cal),
                                    "cmd": [python, "-m", "fine_tuning.selection.calibration", "--output", str(cal)]}]
    for seed in RANDOM_SEEDS:
        out = root / "random" / f"seed_{seed}"
        steps.append({"name": f"random_{seed}", "device": "cpu", "output": str(out / "manifest.json"),
                      "cmd": [python, "-m", "fine_tuning.selection.arms", "--seed", str(seed), "--output-dir", str(out)]})

    def score(name, unit, retain=()):
        out = root / "score" / name
        cmd = [python, "-m", "fine_tuning.selection.select_support", *common, "--unit", unit, "--output-dir", str(out)]
        for path in retain:
            cmd += ["--retain-support", str(path)]
        steps.append({"name": f"score_{name}", "device": "gpu", "output": str(out / "manifest.json"), "cmd": cmd})

    score("pool_run1", "pool")
    score("pool_run2", "pool")  # determinism: bitwise repeat
    random_supports = [root / "random" / f"seed_{seed}" / "support.json" for seed in RANDOM_SEEDS]
    for k in range(SUBSETS):
        score(f"subset_{k}", f"subset_{k}", [random_supports[k]])
    score("diagnostic", "diagnostic",
          [root / "score" / f"subset_{k}" / "support.json" for k in range(SUBSETS)] + random_supports)
    for n in NCURVE_SIZES:
        for d in range(NCURVE_DRAWS):
            score(f"ncurve_n{n}_d{d}", f"ncurve_n{n}_d{d}")
    fd = root / "fd"
    for phase in ("fp32", "fp64", "bf16"):
        steps.append({"name": f"fd_{phase}", "device": "gpu", "output": str(fd / f"fd_{phase}.json"),
                      "cmd": [python, "-m", "fine_tuning.selection.finite_difference", *common, "--phase", phase, "--output-dir", str(fd)]})
    return steps


def execute(root: str | Path, steps: list[dict[str, Any]]) -> dict[str, Any]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    record_path = root / "gate0_run.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {"steps": {}}
    for step in steps:
        out = Path(step["output"])
        if not out.exists():
            print("RUN", step["name"], " ".join(step["cmd"]), flush=True)
            subprocess.run(step["cmd"], check=True)
        record["steps"][step["name"]] = {"cmd": step["cmd"], "output": str(out), "sha256": _sha(out)}
        record_path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return record


def _rows(entry: Mapping[str, Any], channels: list[int]) -> dict[str, torch.Tensor]:
    index = torch.tensor([entry["channels"].index(c) for c in channels])
    return {"gate_proj": entry["gate_proj"].index_select(0, index), "up_proj": entry["up_proj"].index_select(0, index),
            "down_proj": entry["down_proj"].index_select(1, index)}


def crosshalf(retained_d: Mapping[int, Any], retained_k: Mapping[int, Any], support: Mapping[str, Any],
              eta: float = ETA) -> dict[str, float]:
    """Section 8: cos and first-order Delta L_D = -eta (g_D,S . g_k,S) over the support's channel groups."""

    dot = nd = nk = 0.0
    for layer, projections in support["supports"].items():
        channels = list(projections["gate_proj"])
        gd, gk = _rows(retained_d[int(layer)], channels), _rows(retained_k[int(layer)], channels)
        for p in gd:
            a, b = gd[p].double(), gk[p].double()
            dot += float((a * b).sum())
            nd += float(a.pow(2).sum())
            nk += float(b.pow(2).sum())
    return {"dot": dot, "cos": dot / max((nd * nk) ** 0.5, 1e-300), "delta_L_D": -eta * dot}


def _channel_sets(payload: Mapping[str, Any]) -> list[set[int]]:
    return [set(payload["supports"][str(layer)]["gate_proj"]) for layer in range(payload["num_layers"])]


def _jaccard(a: list[set[int]], b: list[set[int]]) -> float:
    return sum(len(x & y) / len(x | y) for x, y in zip(a, b)) / len(a)


def _overlap(a: list[set[int]], b: list[set[int]]) -> float:
    return sum(len(x & y) / len(y) for x, y in zip(a, b)) / len(a)


def metrics(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    score_dir = root / "score"
    out: dict[str, Any] = {}
    scores = {d.name: torch.load(d / "scores.pt") for d in sorted(score_dir.iterdir()) if (d / "scores.pt").exists()}
    supports = {name: read_support(score_dir / name / "support.json") for name in scores}
    out["finite"] = all(bool(torch.isfinite(s).all()) for s in scores.values())
    # degenerate: a constant layer, or fewer positive scores than the support needs (ranking would be arbitrary)
    degenerate = {name: [layer for layer in range(s.shape[0]) if float(s[layer].std()) == 0.0 or
                         int((s[layer] > 0).sum()) < supports[name]["k"]] for name, s in scores.items()}
    out["degenerate_layers"] = {name: layers for name, layers in degenerate.items() if layers}
    a, b = score_dir / "pool_run1" / "scores.pt", score_dir / "pool_run2" / "scores.pt"
    out["determinism"] = {"scores_sha256_equal": _sha(a) == _sha(b),
                          "max_abs_diff": float((scores["pool_run1"] - scores["pool_run2"]).abs().max())}
    pool = _channel_sets(supports["pool_run1"])
    subset_sets = [_channel_sets(supports[f"subset_{k}"]) for k in range(SUBSETS)]
    pairs = [_jaccard(subset_sets[i], subset_sets[j]) for i, j in combinations(range(SUBSETS), 2)]
    out["stability"] = {"pairwise_jaccard": pairs, "mean_jaccard": sum(pairs) / len(pairs),
                        "subset_overlap_with_pool": [_overlap(s, pool) for s in subset_sets]}
    out["ncurve"] = {}
    for n in NCURVE_SIZES:
        values = [_overlap(_channel_sets(supports[f"ncurve_n{n}_d{d}"]), pool) for d in range(NCURVE_DRAWS)]
        mean = sum(values) / len(values)
        out["ncurve"][str(n)] = {"overlap_with_pool": values, "mean": mean,
                                 "sd": (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5}
    retained_d = torch.load(score_dir / "diagnostic" / "retained.pt")
    rows = []
    for k, seed in enumerate(RANDOM_SEEDS):
        retained_k = torch.load(score_dir / f"subset_{k}" / "retained.pt")
        random_support = read_support(root / "random" / f"seed_{seed}" / "support.json")
        rows.append({"subset": k, "importance": crosshalf(retained_d, retained_k, supports[f"subset_{k}"]),
                     "random_seed": seed, "random": crosshalf(retained_d, retained_k, random_support)})
    out["crosshalf"] = rows
    fd = {phase: json.loads((root / "fd" / f"fd_{phase}.json").read_text()) for phase in ("fp64", "bf16")
          if (root / "fd" / f"fd_{phase}.json").exists()}
    out["fd64"] = fd.get("fp64", {}).get("fp64_fd", {}).get("summary")
    bf16 = fd.get("bf16", {})
    out["bf16"] = {k: bf16.get(k) for k in ("bf16_scorer_bitwise_deterministic", "bf16_vs_fp32_sign_agreement",
                                            "bf16_sign_gate_passed", "bf16_fd_vs_fp32_autodiff")}
    checks = {"finite": out["finite"], "no_degenerate_layer": not out["degenerate_layers"],
              "deterministic": out["determinism"]["scores_sha256_equal"],
              "fd64_tolerances": bool(out["fd64"] and out["fd64"]["passed"]),
              "bf16_sign_agreement": bool(out["bf16"]["bf16_sign_gate_passed"]),
              "bf16_deterministic": bool(out["bf16"]["bf16_scorer_bitwise_deterministic"])}
    out["gate0_checks"] = checks
    out["gate0_passed"] = all(checks.values())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=MODEL_REVISION)
    parser.add_argument("--execute", action="store_true", help="run the plan (GPU; requires authorization)")
    parser.add_argument("--metrics", action="store_true", help="compute Gate 0 metrics from existing outputs")
    args = parser.parse_args()
    steps = plan(args.output_root, model=args.model, revision=args.revision)
    if args.metrics:
        result = metrics(args.output_root)
        (Path(args.output_root) / "gate0_metrics.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        print(json.dumps(result["gate0_checks"], indent=1), "passed:", result["gate0_passed"])
    elif args.execute:
        execute(args.output_root, steps)
    else:
        print(json.dumps(steps, indent=1))


if __name__ == "__main__":
    main()
