"""Inventory spot alignment, feature labels and the candidate transfer panel."""

from pathlib import Path
import re
import tarfile

from iliad.io import matrix_axes, spatial_cite_axes, visium_barcode, visium_rna


def unique_spots(labels: list[str], sample: str) -> set[str]:
    spots = set(labels)
    if "" in spots or len(spots) != len(labels):
        raise ValueError(f"{sample}: missing or duplicate spot identifiers")
    return spots


def pla_panel(pair_labels: list[str], config: dict) -> tuple[list[str], int]:
    """Identify protein endpoints after applying the study's PLA probe corrections."""
    panel = set()
    pairs = set()
    corrections = config["left_probe_corrections"]
    excluded = set(config["excluded_probes"])
    for label in pair_labels:
        left, separator, right = label.partition(":")
        if not separator or not left or not right or ":" in right:
            raise ValueError(f"Invalid PLA pair label {label!r}")
        left = corrections.get(left, left)
        if left.endswith("_B") or right.endswith("_A"):
            continue
        left, right = left.removesuffix("_A"), right.removesuffix("_B")
        if left in excluded or right in excluded:
            continue
        panel.update((left, right))
        pairs.add(tuple(sorted((left, right))))
    if not panel:
        raise ValueError("No PLA protein labels passed the study's probe filters")
    return sorted(panel), len(pairs)


def match_candidates(panel: list[str], candidates: dict) -> dict[str, list[str]]:
    def normalized(label: str) -> str:
        label = re.sub(r"^anti[ -]?human[ -]+", "", label, flags=re.IGNORECASE)
        return re.sub(r"[^A-Z0-9]", "", label.upper())

    indexed = []
    for label in panel:
        names = {normalized(label)}
        # GEO's Liu ADT headers append a dot-delimited DNA barcode, often
        # following an annotation. Match the complete primary marker token.
        if re.search(r"\.[ACGT]{15}$", label, flags=re.IGNORECASE):
            names.add(normalized(label.split(".", 1)[0]))
        indexed.append((label, names))
    matches = {}
    for target, entry in candidates.items():
        aliases = {normalized(alias) for alias in entry["aliases"]}
        matches[target] = sorted(
            label for label, names in indexed if names & aliases
        )
    return matches


def summarize_section(
    rna_spots: set[str], protein_spots: set[str], genes: list[str], panel: list[str]
) -> dict:
    paired = rna_spots & protein_spots
    if not paired:
        raise ValueError("No matching RNA and protein spot identifiers")
    symbols = set(genes)
    if not symbols or "" in symbols:
        raise ValueError("Missing RNA gene symbols")
    return {
        "rna_spots": len(rna_spots),
        "protein_spots": len(protein_spots),
        "paired_spots": len(paired),
        "rna_only_spots": len(rna_spots - paired),
        "protein_only_spots": len(protein_spots - paired),
        "rna_features": len(genes),
        "unique_gene_symbols": len(symbols),
        "protein_features": len(panel),
        "protein_panel": sorted(panel),
    }


def inspect_cite(archive: tarfile.TarFile, config: dict) -> tuple[dict, set[str]]:
    rna_sample, protein_sample = config["rna_sample"], config["protein_sample"]
    rna_ids, genes = spatial_cite_axes(archive, rna_sample)
    protein_ids, panel = spatial_cite_axes(archive, protein_sample)
    summary = summarize_section(
        unique_spots(rna_ids, rna_sample), unique_spots(protein_ids, protein_sample), genes, panel
    )
    summary.update(section=config["section"], rna_sample=rna_sample, protein_sample=protein_sample)
    return summary, set(genes)


def inspect_sprox(
    archive: tarfile.TarFile, section: str, config: dict, probes: dict
) -> tuple[dict, set[str]]:
    prefix = f"{config['rna_sample']}_{section}"
    rna_ids, genes, in_tissue = visium_rna(archive, prefix)
    pairs, protein_ids = matrix_axes(
        archive, f"{config['pla_sample']}_{section}-PLA_count_matrix.txt.gz"
    )
    rna_spots = unique_spots(rna_ids, prefix)
    protein_spots = unique_spots([visium_barcode(label) for label in protein_ids], section)
    panel, pair_count = pla_panel(pairs, probes)
    summary = summarize_section(rna_spots, protein_spots, genes, panel)
    summary.update(
        config,
        in_tissue_rna_spots=len(rna_spots & in_tissue),
        in_tissue_paired_spots=len(rna_spots & protein_spots & in_tissue),
        deposited_pla_features=len(pairs),
        unique_filtered_pla_pairs=pair_count,
    )
    return summary, set(genes)


def inspect_data(data_dir: Path, datasets: dict, candidates: dict) -> dict:
    training, transfer = datasets["spatial_cite"], datasets["sprox"]
    with tarfile.open(data_dir / training["archive"], "r:*") as archive:
        cite, training_genes = inspect_cite(archive, training)

    sections = {}
    shared_genes = training_genes.copy()
    with tarfile.open(data_dir / transfer["archive"], "r:*") as archive:
        for section, config in transfer["sections"].items():
            summary, genes = inspect_sprox(archive, section, config, transfer["pla_probes"])
            summary["shared_gene_symbols_with_spatial_cite"] = len(training_genes & genes)
            summary["candidate_labels"] = match_candidates(summary["protein_panel"], candidates)
            sections[section] = summary
            shared_genes.intersection_update(genes)

    cite["candidate_labels"] = match_candidates(cite["protein_panel"], candidates)
    panels = [cite, *sections.values()]
    shared = [
        target for target in candidates
        if all(panel["candidate_labels"][target] for panel in panels)
    ]
    needs_review = [
        target for target in candidates
        if any(len(panel["candidate_labels"][target]) != 1 for panel in panels)
    ]
    return {
        "schema_version": 1,
        "input_archives": [training["archive"], transfer["archive"]],
        "spatial_cite": cite,
        "sprox_sections": sections,
        "shared_gene_symbols_across_all_sections": len(shared_genes),
        "transfer_candidates_present_in_all_sections": shared,
        "transfer_candidates_needing_review": needs_review,
    }
