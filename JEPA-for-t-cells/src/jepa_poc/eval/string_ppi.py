"""STRING PPI relatedness ground truth (benchmarking.md Task 3).

Reduces the STRING human protein-protein interaction network
(https://string-db.org, v12.0) to a ``gene_symbol -> set[related gene_symbol]``
mapping restricted to a candidate gene pool, using
``combined_score >= score_threshold`` (STRING scores are on a 0-1000 scale;
700 is STRING's own "high confidence" cutoff) as the relatedness edge.

Reconstructed module: the original ``string_ppi.py`` was lost from this
machine (only a stale ``.pyc`` survived in ``__pycache__``, with no git
history and no local edit-history snapshot to recover from -- unlike
``data/loader.py`` and ``models/jepa_recon.py``). This is a from-scratch
reimplementation against the standard STRING v12.0 file layout, matching the
call signature ``retrieval.build_relatedness_string`` already expects.

Expected files in ``string_dir`` (STRING v12.0 naming, gzip or plain text):
  9606.protein.info.v12.0.txt.gz     - protein_id -> preferred_name (gene symbol)
  9606.protein.aliases.v12.0.txt.gz  - protein_id -> alias (fallback symbol lookup)
  9606.protein.links.v12.0.txt.gz    - "protein1 protein2 combined_score" edge list
"""

from __future__ import annotations

import gzip
from pathlib import Path


def _open(path: Path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def _find_file(string_dir: Path, token: str) -> Path:
    matches = sorted(string_dir.glob(f"*{token}*"))
    if not matches:
        raise FileNotFoundError(
            f"STRING file matching '*{token}*' not found in {string_dir} "
            "(download the v12.0 protein.info / protein.aliases / protein.links "
            "files from https://string-db.org for organism 9606)"
        )
    return matches[0]


def _load_symbol_map(string_dir: Path, want: set[str]) -> dict[str, str]:
    """protein_id -> gene symbol, preferring ``preferred_name`` and falling back
    to ``protein.aliases`` for any requested symbol not covered."""

    id_to_symbol: dict[str, str] = {}
    info_path = _find_file(string_dir, "protein.info")
    with _open(info_path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        name_col = header.index("preferred_name") if "preferred_name" in header else 1
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= name_col:
                continue
            pid, name = parts[0], parts[name_col]
            if name in want:
                id_to_symbol[pid] = name

    missing = want - set(id_to_symbol.values())
    if missing:
        aliases_matches = sorted(string_dir.glob("*protein.aliases*"))
        if aliases_matches:
            with _open(aliases_matches[0]) as fh:
                fh.readline()  # header
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 2:
                        continue
                    pid, alias = parts[0], parts[1]
                    if alias in missing and pid not in id_to_symbol:
                        id_to_symbol[pid] = alias
    return id_to_symbol


def build_relatedness(
    symbols: list[str],
    string_dir: str | Path = "data/string",
    score_threshold: int = 700,
) -> tuple[dict[str, set[str]], dict]:
    """Two symbols are related if STRING links them with combined_score >= threshold.

    Returns ``(related, stats)``: ``related`` maps every requested symbol to the
    set of other requested symbols it is linked to; ``stats`` reports mapping /
    filtering coverage for sanity-checking.
    """

    string_dir = Path(string_dir)
    want = set(symbols)
    related: dict[str, set[str]] = {s: set() for s in symbols}

    id_to_symbol = _load_symbol_map(string_dir, want)
    if not id_to_symbol:
        raise FileNotFoundError(
            f"None of the {len(symbols)} requested gene symbols were found in the "
            f"STRING protein.info/aliases files under {string_dir}"
        )

    links_path = _find_file(string_dir, "protein.links")
    n_edges_scanned = 0
    n_edges_kept = 0
    with _open(links_path) as fh:
        fh.readline()  # header: "protein1 protein2 combined_score"
        for line in fh:
            parts = line.split()
            if len(parts) < 3:
                continue
            p1, p2, score_str = parts[0], parts[1], parts[-1]
            if p1 not in id_to_symbol or p2 not in id_to_symbol:
                continue
            n_edges_scanned += 1
            try:
                score = int(score_str)
            except ValueError:
                continue
            if score < score_threshold:
                continue
            a, b = id_to_symbol[p1], id_to_symbol[p2]
            if a == b:
                continue
            related[a].add(b)
            related[b].add(a)
            n_edges_kept += 1

    stats = {
        "n_symbols_requested": len(symbols),
        "n_symbols_mapped": len(id_to_symbol),
        "n_candidate_edges_scanned": n_edges_scanned,
        "n_edges_kept": n_edges_kept,
        "score_threshold": score_threshold,
    }
    return related, stats
