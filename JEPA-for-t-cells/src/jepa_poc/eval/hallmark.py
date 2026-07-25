"""MSigDB Hallmark gene set parsing and gene -> primary-category assignment.

Gene set file: ``data/genesets/MSigDB_Hallmark_2020.symbols.gmt`` (copied from
the sibling BulkFormer repo's ``andes_signature_validation/genesets/`` so this
repo doesn't depend on an external path). GMT format is one hallmark per line:
``name \\t description \\t gene1 \\t gene2 \\t ...``.

Many genes belong to multiple hallmark sets. We break ties by assigning each
gene to its *smallest* matching set (most specific/least generic signature),
with alphabetical order as a final deterministic tiebreak among equal-size
sets.
"""

from __future__ import annotations

from pathlib import Path

OTHER_CATEGORY = "other/unannotated"

DEFAULT_GMT_PATH = Path(__file__).resolve().parents[3] / "data" / "genesets" / "MSigDB_Hallmark_2020.symbols.gmt"


def parse_gmt(path: str | Path = DEFAULT_GMT_PATH) -> dict[str, set[str]]:
    gene_sets: dict[str, set[str]] = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        fields = line.rstrip("\n").split("\t")
        name, genes = fields[0], [g for g in fields[2:] if g]
        gene_sets[name] = set(genes)
    return gene_sets


def assign_primary_category(genes: list[str], gene_sets: dict[str, set[str]]) -> dict[str, tuple[str, int]]:
    """Map each gene to (primary_category, n_hallmark_sets_matched).

    Primary category = smallest matching hallmark set (most specific), ties
    broken alphabetically by hallmark name. Genes matching no set get
    ``OTHER_CATEGORY`` with a match count of 0.
    """
    sizes = {name: len(members) for name, members in gene_sets.items()}
    result: dict[str, tuple[str, int]] = {}
    for gene in genes:
        matches = sorted((name for name, members in gene_sets.items() if gene in members), key=lambda n: (sizes[n], n))
        if matches:
            result[gene] = (matches[0], len(matches))
        else:
            result[gene] = (OTHER_CATEGORY, 0)
    return result
