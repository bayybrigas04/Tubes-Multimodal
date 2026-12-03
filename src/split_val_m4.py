"""Buat random split dan grouped split kueri validasi Milestone 4.

Kelompok 03 — Aryasatya Widyatna Akbar (123140164).
IF25-40304 Pembelajaran Mesin Multimodal — I Wayan Wiprayoga Wisesa.
Kandidat galeri tetap seluruh pasangan dari val.csv; tidak ada data latih baru.
"""

import argparse
import csv
import random
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

SEEDS = (42, 123, 456)
N_EVAL = 55
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_VAL = SCRIPT_DIR.parent / (Path("bundle-mahasiswa") / "bundle-mahasiswa" / "bundle-mahasiswa" / "val.csv")
MANIFEST_COLUMNS = ("scheme", "seed", "image_id", "category", "query_partition")
SUMMARY_COLUMNS = ("scheme", "seed", "category", "n_eval", "n_rest", "n_gallery")


def read_categories(path: Path) -> dict[str, str]:
    """Baca kategori per image_id; tolak kolom hilang, nilai kosong, atau ID duplikat."""
    by_id: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"image_id", "category"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV harus memuat kolom image_id dan category.")
        for row in reader:
            image_id, category = row["image_id"], row["category"]
            if not image_id or not image_id.strip() or not category or not category.strip():
                raise ValueError(f"image_id atau category kosong pada baris {reader.line_num}.")
            if image_id in by_id:
                raise ValueError(f"image_id duplikat pada baris {reader.line_num}: {image_id}")
            by_id[image_id] = category
    return by_id


def select_grouped_categories(counts: Counter[str]) -> list[tuple[str, ...]]:
    """Pilih satu kombinasi kategori utuh per seed; kombinasi tidak dipakai ulang."""
    categories = sorted(counts)
    options = [
        group
        for size in range(1, len(categories))
        for group in combinations(categories, size)
        if sum(counts[category] for category in group) == N_EVAL
    ]
    if len(options) < len(SEEDS):
        raise ValueError(f"Perlu {len(SEEDS)} kombinasi berbeda yang berjumlah {N_EVAL} kueri.")
    return [options.pop(random.Random(seed).randrange(len(options))) for seed in SEEDS]


def main() -> None:
    """Hitung semua pembagian sebelum menulis manifest dan ringkasan ke folder output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-csv", type=Path, default=DEFAULT_VAL, help="Lokasi val.csv.")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR, help="Folder hasil CSV.")
    args = parser.parse_args()

    try:
        by_id = read_categories(args.val_csv)
        counts = Counter(by_id.values())
        grouped = select_grouped_categories(counts)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = args.output_dir / "split_val_m4.csv"
        summary_path = args.output_dir / "ringkasan_split_val_m4.csv"
        if args.val_csv.exists() and any(
            path.resolve() == args.val_csv.resolve()
            or (path.exists() and path.samefile(args.val_csv))
            for path in (manifest_path, summary_path)
        ):
            raise ValueError("Berkas input tidak boleh menjadi berkas output.")
        with TemporaryDirectory(dir=args.output_dir) as tmp:
            staged_manifest = Path(tmp) / manifest_path.name
            staged_summary = Path(tmp) / summary_path.name
            with (
                staged_manifest.open("w", encoding="utf-8", newline="") as manifest,
                staged_summary.open("w", encoding="utf-8", newline="") as summary,
            ):
                write_splits(by_id, counts, grouped, manifest, summary)
            staged_summary.replace(summary_path)
            staged_manifest.replace(manifest_path)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Gagal membuat split: {exc}\n")

    print(f"{len(SEEDS) * 2} split: {N_EVAL} eval, {len(by_id) - N_EVAL} rest, {len(by_id)} galeri per split.")
    print(manifest_path)
    print(summary_path)


def write_splits(
    by_id: dict[str, str], counts: Counter[str], grouped: list[tuple[str, ...]],
    manifest: TextIO, summary: TextIO,
) -> None:
    """Tulis keanggotaan kueri dan jumlah per kategori untuk setiap skema dan seed."""
    manifest_writer, summary_writer = csv.writer(manifest), csv.writer(summary)
    manifest_writer.writerow(MANIFEST_COLUMNS)
    summary_writer.writerow(SUMMARY_COLUMNS)
    for seed, selected in zip(SEEDS, grouped, strict=True):
        evaluations = {
            "random": set(random.Random(seed).sample(sorted(by_id), N_EVAL)),
            "grouped": {image_id for image_id, category in by_id.items() if category in selected},
        }
        for scheme, eval_ids in evaluations.items():
            eval_counts = Counter(by_id[image_id] for image_id in eval_ids)
            for image_id, category in by_id.items():
                partition = "eval" if image_id in eval_ids else "rest"
                manifest_writer.writerow((scheme, seed, image_id, category, partition))
            for category in sorted(counts):
                n_eval = eval_counts[category]
                summary_writer.writerow((scheme, seed, category, n_eval, counts[category] - n_eval, counts[category]))


if __name__ == "__main__":
    main()
