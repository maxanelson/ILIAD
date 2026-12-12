#!/usr/bin/env python3
"""Download and inventory the processed ILIAD GEO supplements."""

import argparse
import json
from pathlib import Path
import sys
import tarfile
from tempfile import NamedTemporaryFile

import yaml

from iliad.io import download_archive
from iliad.qc import inspect_data


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--report", type=Path, default=ROOT / "data/processed/phase1_qc.json")
    parser.add_argument("--download", action="store_true", help="Fetch missing GEO TAR archives.")
    args = parser.parse_args()

    datasets = yaml.safe_load((ROOT / "configs/datasets.yaml").read_text(encoding="utf-8"))
    candidates = yaml.safe_load((ROOT / "configs/ligands.yaml").read_text(encoding="utf-8"))
    errors = []
    for name in ("spatial_cite", "sprox"):
        source = datasets[name]
        destination = args.data_dir / source["archive"]
        if destination.is_file():
            continue
        if args.download:
            try:
                print(f"Fetching {source['accession']}", file=sys.stderr)
                download_archive(source["url"], destination)
            except (OSError, ValueError, tarfile.TarError) as error:
                errors.append(f"{destination.name}: {error}")
        if not destination.is_file():
            errors.append(f"Save {source['url']} to {destination}")

    if errors:
        parser.exit(1, "\n".join(errors) + "\n")

    try:
        report = inspect_data(args.data_dir, datasets, candidates["transfer_candidates"])
        payload = json.dumps(report, indent=2) + "\n"
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=args.report.parent, suffix=".part", delete=False
        ) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(payload)
                stream.close()
                temporary.replace(args.report)
            finally:
                temporary.unlink(missing_ok=True)
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f"Inspection failed: {error}\n")

    print(payload, end="")
    print(f"Report saved to {args.report}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
