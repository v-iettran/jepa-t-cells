"""Score Tasks 1-4 (benchmarking.md) over one or more cached embeddings.

Reconstructed script: the original scoring script that produced
``runs/benchmark/benchmark_results.json`` / ``benchmark_table.md`` was lost
from this machine (no source, no bytecode, no git history, no local
edit-history snapshot). This is a from-scratch reimplementation against the
``BenchmarkEvaluator`` class in ``jepa_poc.eval.tasks``, which *is* intact and
authoritative for what Tasks 1-4 compute -- only the driver/reporting glue is
being rewritten here.

It consumes the ``embeddings.npz`` caches already on disk under
``runs/benchmark/<model>/`` (built by whatever originally produced them; each
cache holds ``control_z/expr/cond``, ``train_z/expr/cond/gene`` and
``test_z/expr/cond/gene``) and re-runs Tasks 1-4 with the corrected
``delta_metrics`` (see ``jepa_poc/eval/perturbation.py`` -- Tasks 1/2 used to
leak the decoder's own reconstruction bias into both sides of the
delta-Pearson correlation).

Usage:
    PYTHONPATH=src python scripts/score_benchmark.py \
        --cache exp1=runs/benchmark/exp1/embeddings.npz \
        --cache arm1=runs/benchmark/arm1/embeddings.npz \
        --cache arm2=runs/benchmark/arm2/embeddings.npz \
        --cache pca=runs/benchmark/pca/embeddings.npz \
        --cache scvi=runs/benchmark/scvi/embeddings.npz \
        --cache exp4_armA=runs/benchmark/exp4_armA/embeddings_none.npz \
        --out-dir runs/benchmark
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from jepa_poc.eval.tasks import BenchmarkEvaluator

_SOURCES = ["string", "corum", "reactome"]
_RETRIEVAL_KS = [10, 50]
_TOP_KS = [20, 100]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_cache(name: str, path: Path) -> dict:
    npz = np.load(path, allow_pickle=True)
    cache = {k: npz[k] for k in npz.files}
    cache["model"] = name
    if "latent_dim" not in cache:
        cache["latent_dim"] = cache["control_z"].shape[1]
    return cache


def score_one(name: str, path: Path, *, device: str, sources: list[str], ks: list[int],
              top_ks: list[int], min_cells: int, string_threshold: int, max_set_size: int) -> dict:
    _log(f"===== scoring {name} ({path}) =====")
    cache = _load_cache(name, path)
    ev = BenchmarkEvaluator(cache, device=device)

    _log(f"[{name}] Tasks 1-2 (decode held-out)")
    tasks_1_2 = ev.tasks_1_2(top_ks)

    _log(f"[{name}] Task 3 (retrieval: {sources})")
    task_3 = ev.task_3(sources, ks, min_cells=min_cells, string_threshold=string_threshold,
                        max_set_size=max_set_size)

    _log(f"[{name}] Task 4 (effect-size stratification)")
    task_4 = ev.task_4(top_ks, ks, sources, min_cells=min_cells, string_threshold=string_threshold,
                        max_set_size=max_set_size)

    return {
        "latent_dim": int(ev.latent_dim),
        "tasks_1_2": tasks_1_2,
        "task_3": task_3,
        "task_4": task_4,
    }


def _fmt(v, spec: str = ".3f") -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    try:
        return format(v, spec)
    except (TypeError, ValueError):
        return str(v)


def render_table(results: dict[str, dict], sources: list[str], headline_k: int) -> str:
    lines = [
        "# Consolidated benchmark (Tasks 1-4)",
        "",
        "_Held-out decode = strict held-out genes. Retrieval mAP/recall over all "
        f"signatures. Headline recall@{headline_k}. p@20. Task 4 = strong-effect stratum._",
        "",
        "## Tasks 1-2 - Decode held-out perturbations (\u0394-Pearson)",
        "",
        "| model | dim | ridge \u0394-pearson | MLP(mean z) \u0394-pearson | gap (MLP-ridge) | ridge p@20 | MLP val MSE |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        t12 = r["tasks_1_2"]
        lin = t12["linear_ridge"]["overall"]
        mlp = t12["mlp_decode_meanz"]["overall"]
        lines.append(
            f"| {name} | {r['latent_dim']} | {_fmt(lin['delta_pearson'])} | {_fmt(mlp['delta_pearson'])} | "
            f"{_fmt(t12['gap_mlp_minus_ridge'])} | {_fmt(lin['precision_at_20'], '.2f')} | "
            f"{_fmt(t12['mlp_val_mse'])} |"
        )

    lines += ["", "## Task 3 - Perturbation retrieval (all queries)", ""]
    header = ["model"] + [f"{s} mAP" for s in sources] + [f"{s} R@{headline_k}" for s in sources]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for name, r in results.items():
        t3 = r["task_3"]
        row = [name]
        for s in sources:
            summ = t3.get(s, {}).get("all_queries", {})
            row.append(_fmt(summ.get("mAP")))
        for s in sources:
            summ = t3.get(s, {}).get("all_queries", {})
            row.append(_fmt(summ.get(f"recall_at_{headline_k}")))
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## Task 4 - Strong-effect stratum", ""]
    header4 = ["model", "n(strong)", "ridge \u0394-pearson", "MLP \u0394-pearson", "gap (MLP-ridge)"] + [f"{s} mAP" for s in sources]
    lines.append("| " + " | ".join(header4) + " |")
    lines.append("|" + "---|" * len(header4))
    for name, r in results.items():
        strong = r["task_4"].get("decode_by_stratum", {}).get("strong", {})
        row = [
            name,
            str(strong.get("n_perturbations", 0)),
            _fmt(strong.get("linear_delta_pearson")),
            _fmt(strong.get("mlp_delta_pearson")),
            _fmt(strong.get("gap_mlp_minus_ridge")),
        ]
        for s in sources:
            row.append(_fmt(r["task_4"].get("retrieval_by_stratum", {}).get(s, {}).get("strong", {}).get("mAP")))
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", action="append", required=True, metavar="NAME=PATH",
                     help="Repeatable: model name and path to its embeddings.npz cache.")
    ap.add_argument("--out-dir", default="runs/benchmark")
    ap.add_argument("--out-name", default="benchmark_results", help="Basename (no extension) for outputs.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sources", nargs="+", default=_SOURCES)
    ap.add_argument("--ks", nargs="+", type=int, default=_RETRIEVAL_KS)
    ap.add_argument("--top-ks", nargs="+", type=int, default=_TOP_KS)
    ap.add_argument("--min-cells", type=int, default=20)
    ap.add_argument("--string-threshold", type=int, default=700)
    ap.add_argument("--max-set-size", type=int, default=200)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    for spec in args.cache:
        name, path = spec.split("=", 1)
        results[name] = score_one(
            name, Path(path), device=args.device, sources=args.sources, ks=args.ks,
            top_ks=args.top_ks, min_cells=args.min_cells, string_threshold=args.string_threshold,
            max_set_size=args.max_set_size,
        )

    out_json = out_dir / f"{args.out_name}.json"
    out_json.write_text(json.dumps(results, indent=2))
    _log(f"Wrote {out_json}")

    table = render_table(results, args.sources, headline_k=args.ks[0])
    out_md = out_dir / f"{args.out_name.replace('_results', '_table')}.md"
    out_md.write_text(table)
    _log(f"Wrote {out_md}")
    print("\n" + table)


if __name__ == "__main__":
    main()
