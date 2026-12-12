"""Read the deposited GEO supplements without extracting them to disk."""

from contextlib import contextmanager
import csv
import fnmatch
import gzip
import io
from itertools import chain
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def download_archive(url: str, destination: Path) -> None:
    """Download to a temporary sibling and publish a readable TAR."""
    if destination.is_file():
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as file:
        temporary = Path(file.name)
    try:
        with urlopen(url, timeout=60) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
            size = response.headers.get("Content-Length")
            if size is not None and output.tell() != int(size):
                raise ValueError(f"Incomplete download for {destination.name}")
        with tarfile.open(temporary, "r:*") as archive:
            if not archive.getmembers():
                raise ValueError(f"Empty archive for {destination.name}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def member_text(archive: tarfile.TarFile, pattern: str):
    matches = [
        member for member in archive.getmembers()
        if member.isfile() and fnmatch.fnmatchcase(PurePosixPath(member.name).name, pattern)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"{Path(archive.name).name}: expected one member matching {pattern!r}, "
            f"found {len(matches)}"
        )

    member = matches[0]
    with archive.extractfile(member) as raw:
        binary = gzip.GzipFile(fileobj=raw) if member.name.endswith(".gz") else raw
        with io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as stream:
            yield stream


def matrix_axes(archive: tarfile.TarFile, pattern: str) -> tuple[list[str], list[str]]:
    """Read labels of a TSV matrix with a leading row ID field."""
    with member_text(archive, pattern) as stream:
        header = next(csv.reader([next(stream, "")], delimiter="\t"))
        first_row = next(stream, "").rstrip("\r\n")
        width = first_row.count("\t") + 1
        if len(header) == width:
            header = header[1:]
        if len(header) != width - 1 or not first_row or not header:
            raise ValueError(f"{pattern}: missing or malformed matrix header")

        row_ids = []
        for row in chain((first_row,), stream):
            row = row.rstrip("\r\n")
            if row.count("\t") != width - 1:
                raise ValueError(f"{pattern}: inconsistent row width at line {len(row_ids) + 2}")
            field = row.split("\t", 1)[0]
            row_ids.append(next(csv.reader([field], delimiter="\t"))[0].strip() if field else "")
    column_ids = [field.strip() for field in header]
    if "" in row_ids or "" in column_ids:
        raise ValueError(f"{pattern}: empty row or column ID")
    return row_ids, column_ids


def spatial_cite_axes(archive: tarfile.TarFile, sample: str) -> tuple[list[str], list[str]]:
    """Return pixel IDs and feature labels, identifying pixels by their grid coordinates."""
    rows, columns = matrix_axes(archive, f"{sample}_*.tsv*")
    row_spots = all(re.fullmatch(r"\d+[xX]\d+", label) for label in rows)
    column_spots = all(re.fullmatch(r"\d+[xX]\d+", label) for label in columns)
    if row_spots == column_spots:
        raise ValueError(f"{sample}: expected one axis with XxY pixel IDs")
    return (rows, columns) if row_spots else (columns, rows)


def visium_barcode(label: str) -> str:
    """Normalize the optional single-library suffix on Visium spot IDs."""
    return label[:-2] if re.fullmatch(r"[ACGTN]+-1", label) else label


def visium_rna(
    archive: tarfile.TarFile, prefix: str
) -> tuple[list[str], list[str], set[str]]:
    with member_text(archive, f"{prefix}_barcodes.tsv.gz") as stream:
        barcodes = [visium_barcode(line.strip()) for line in stream]
    with member_text(archive, f"{prefix}_features.tsv.gz") as stream:
        features = list(csv.reader(stream, delimiter="\t"))
    if any(len(feature) < 2 for feature in features):
        raise ValueError(f"{prefix}: expected feature IDs and names")
    with member_text(archive, f"{prefix}_matrix.mtx.gz") as stream:
        if not next(stream, "").startswith("%%MatrixMarket matrix coordinate"):
            raise ValueError(f"{prefix}: expected a coordinate Matrix Market header")
        dimensions = next((line.split() for line in stream if not line.startswith("%")), [])
    if len(dimensions) != 3 or tuple(map(int, dimensions[:2])) != (len(features), len(barcodes)):
        raise ValueError(f"{prefix}: matrix dimensions do not match the features and barcodes")
    genes = [
        feature[1].strip() for feature in features
        if len(feature) == 2 or (len(feature) >= 3 and feature[2] == "Gene Expression")
    ]

    with member_text(archive, f"{prefix}_tissue_positions.csv.gz") as stream:
        positions = csv.DictReader(stream)
        if not {"barcode", "in_tissue"}.issubset(positions.fieldnames or []):
            raise ValueError(f"{prefix}: positions must include barcode and in_tissue columns")
        in_tissue = {
            visium_barcode(row["barcode"]) for row in positions if row["in_tissue"] == "1"
        }
    return barcodes, genes, in_tissue
