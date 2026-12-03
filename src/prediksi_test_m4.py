"""Skrip reproduksi final M4: prediksi bundle test privat (Kelompok 03 · Titut Encoder).

Menghasilkan ``hasil_test_kelompok_03.csv`` menggunakan model final M2–M3:
SigLIP 2 Base (``ViT-B-16-SigLIP2-256``, ``webli``, dibekukan) + ``ProyeksiResidual``
teks Indonesia (seed 42, 123, 456, agregasi rata-rata skor kosinus tiga seed).

Atribusi Data:
    SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id), turunan dari
    SEACrowd/sea-vl_crowdsourcing; lisensi CC BY-SA 4.0
    (https://creativecommons.org/licenses/by-sa/4.0/).
    Sitasi: Cahyawijaya et al. (2025), "Crowdsource, Crawl, or Generate? Creating
    SEA-VL, a Multicultural Vision-Language Dataset for Southeast Asia", ACL 2025.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from torch.nn.functional import normalize

ROOT = Path(__file__).resolve().parent.parent
SEEDS = (42, 123, 456)
TEMPERATURE = 0.07
ENCODER_NAME = "SigLIP 2 Base"
ENCODER_MODEL = "ViT-B-16-SigLIP2-256"
ENCODER_PRETRAINED = "webli"
OFFICIAL_M2_SHA256 = {
    42: "dbcfd5d8366e014320ee984d22719098e608060ccd728c5af301f6fcc0ddc92d",
    123: "c2039d40baf82bb6701f44159f417b3a8bc41a86c2a5849e3d6c5c9a2d34c300",
    456: "56cee5f479b00e83fc91701163c135cbdfef0da8cfca5078d75794440eb6506c",
}
SUBMISSION_COLUMNS = ("arah", "query_id", "rank", "hasil_id")
ATTRIBUTION_NOTICE = (
    "SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id, turunan "
    "SEACrowd/sea-vl_crowdsourcing), CC BY-SA 4.0 "
    "(https://creativecommons.org/licenses/by-sa/4.0/), "
    "Cahyawijaya et al. (ACL 2025)."
)


class ProyeksiResidual(torch.nn.Module):
    """Proyeksi linear residual teks Indonesia: L2(x + W(x) + b)."""

    def __init__(self, dim: int, zero_init: bool = False) -> None:
        if dim <= 0:
            raise ValueError(f"Dimensi proyeksi harus positif, ditemukan {dim}.")
        super().__init__()
        self.W = torch.nn.Linear(dim, dim, bias=True)
        if zero_init:
            torch.nn.init.zeros_(self.W.weight)
            torch.nn.init.zeros_(self.W.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x + self.W(x)
        return out / out.norm(dim=-1, keepdim=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def norm_caption(text: str) -> str:
    cleaned = str(text).split("\t")[0]
    return re.sub(r"[^\w\s]", "", cleaned.lower()).strip()


def resolve_image_path(root: Path, rel_file: str) -> Path:
    for candidate in (root / rel_file, root / "images" / Path(rel_file).name):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Gambar tidak ditemukan di {root}: {rel_file}")


def auto_detect_train_dir(explicit: Path | None) -> Path | None:
    candidates = [explicit] if explicit is not None else [
        ROOT / "data",
        Path.home() / "Downloads" / "bundle-mahasiswa" / "bundle-mahasiswa",
        Path.home() / "Downloads" / "bundle-mahasiswa",
    ]
    for cand in candidates:
        if cand is not None and (cand / "train.csv").is_file() and (cand / "val.csv").is_file():
            return cand
    return None


def load_test_bundle(test_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    """Baca dan validasi galeri-test.csv, kueri-test.csv, serta keberadaan gambar."""
    gal_path = test_dir / "galeri-test.csv"
    q_path = test_dir / "kueri-test.csv"
    if not gal_path.is_file() or not q_path.is_file():
        raise FileNotFoundError(f"Pastikan {gal_path} dan {q_path} tersedia.")

    galeri = pd.read_csv(gal_path)
    kueri = pd.read_csv(q_path)
    if missing := set(("image_id", "file")) - set(galeri.columns):
        raise ValueError(f"galeri-test.csv kekurangan kolom: {sorted(missing)}")
    if missing := set(("query_id", "arah", "teks")) - set(kueri.columns):
        raise ValueError(f"kueri-test.csv kekurangan kolom: {sorted(missing)}")

    if galeri["image_id"].duplicated().any():
        raise ValueError("image_id duplikat ditemukan di galeri-test.csv.")
    if kueri["query_id"].duplicated().any():
        raise ValueError("query_id duplikat ditemukan di kueri-test.csv.")
    for col in ("image_id", "file"):
        if galeri[col].fillna("").astype(str).str.strip().eq("").any():
            raise ValueError(f"galeri-test.csv memiliki nilai kosong pada kolom {col}.")
    for col in ("query_id", "arah", "teks"):
        if kueri[col].fillna("").astype(str).str.strip().eq("").any():
            raise ValueError(f"kueri-test.csv memiliki nilai kosong pada kolom {col}.")
    if not kueri["arah"].eq("teks_ID->gambar").all():
        raise ValueError("Seluruh baris kueri-test.csv diharapkan memiliki arah 'teks_ID->gambar'.")

    image_paths = [resolve_image_path(test_dir, f) for f in galeri["file"]]
    return galeri, kueri, image_paths


@torch.inference_mode()
def encode_images(
    model: torch.nn.Module,
    preprocess,
    paths: list[Path],
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    chunks = []
    for start in range(0, len(paths), batch_size):
        tensors = []
        for path in paths[start : start + batch_size]:
            with Image.open(path) as im:
                tensors.append(preprocess(im.convert("RGB")))
        feats = model.encode_image(torch.stack(tensors).to(device)).float()
        chunks.append(normalize(feats, dim=-1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


@torch.inference_mode()
def encode_texts(
    model: torch.nn.Module,
    tokenizer,
    texts: list[str],
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    chunks = []
    for start in range(0, len(texts), batch_size):
        toks = tokenizer(texts[start : start + batch_size]).to(device)
        feats = model.encode_text(toks).float()
        chunks.append(normalize(feats, dim=-1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def load_checkpoints_from_path(
    ckpt_path: Path, seeds: tuple[int, ...], verify_official_hash: bool = True
) -> tuple[dict[int, bytes], dict[int, str]]:
    """Baca checkpoint .pt dari file .zip atau direktori dan cek SHA-256."""
    payloads: dict[int, bytes] = {}
    hashes: dict[int, str] = {}
    if ckpt_path.is_file() and ckpt_path.suffix.lower() == ".zip":
        with ZipFile(ckpt_path) as archive:
            for seed in seeds:
                filename = f"projection_best_seed_{seed}.pt"
                matches = [n for n in archive.namelist() if PurePosixPath(n).name == filename]
                if len(matches) != 1:
                    raise ValueError(f"{ckpt_path.name}: butuh tepat satu {filename}, ada {len(matches)}.")
                data = archive.read(matches[0])
                digest = sha256_bytes(data)
                if verify_official_hash and digest != OFFICIAL_M2_SHA256.get(seed):
                    raise ValueError(f"SHA-256 checkpoint seed {seed} tidak cocok dengan M2/M3 resmi.")
                payloads[seed] = data
                hashes[seed] = digest
    elif ckpt_path.is_dir():
        for seed in seeds:
            pt_file = ckpt_path / f"projection_best_seed_{seed}.pt"
            if not pt_file.is_file():
                raise FileNotFoundError(f"Checkpoint tidak ditemukan: {pt_file}")
            data = pt_file.read_bytes()
            digest = sha256_bytes(data)
            if verify_official_hash and digest != OFFICIAL_M2_SHA256.get(seed):
                raise ValueError(f"SHA-256 checkpoint seed {seed} tidak cocok dengan M2/M3 resmi.")
            payloads[seed] = data
            hashes[seed] = digest
    else:
        raise FileNotFoundError(f"Path checkpoint harus berupa .zip atau folder valid: {ckpt_path}")
    return payloads, hashes


def _info_nce(a: torch.Tensor, b: torch.Tensor, temperature: float = TEMPERATURE) -> torch.Tensor:
    logits = (a @ b.T) / temperature
    labels = torch.arange(len(logits), device=logits.device)
    return 0.5 * (
        torch.nn.functional.cross_entropy(logits, labels)
        + torch.nn.functional.cross_entropy(logits.T, labels)
    )


def reproduce_m2_checkpoints(
    model: torch.nn.Module,
    preprocess,
    tokenizer,
    train_dir: Path,
    cache_dir: Path,
    seeds: tuple[int, ...],
    device: torch.device,
    batch_image: int,
    batch_text: int,
) -> tuple[dict[int, bytes], dict[int, str]]:
    """Latih ulang ProyeksiResidual di CPU sesuai protokol M2 jika .pt belum tersedia."""
    with (train_dir / "train.csv").open(encoding="utf-8-sig", newline="") as f_tr:
        train_rows = list(csv.DictReader(f_tr))
    with (train_dir / "val.csv").open(encoding="utf-8-sig", newline="") as f_va:
        val_rows = list(csv.DictReader(f_va))

    emb_cache = cache_dir / "siglip2_train_cache"
    img_npy, ti_npy = emb_cache / "img.npy", emb_cache / "ti.npy"
    if img_npy.is_file() and ti_npy.is_file():
        tr_img_all = np.load(img_npy)
        tr_ti_all = np.load(ti_npy)
        if len(tr_img_all) != len(train_rows) or len(tr_ti_all) != len(train_rows):
            raise ValueError("Ukuran cache embedding train tidak cocok dengan train.csv.")
        print(f"[INFO] Memuat cache embedding train dari {emb_cache}")
    else:
        print(f"[INFO] Menghitung embedding train.csv ({len(train_rows)} baris) dengan encoder beku...")
        train_paths = [resolve_image_path(train_dir, r["file"]) for r in train_rows]
        caps_id = [str(r["caption_id"]).split("\t")[0].strip() for r in train_rows]
        tr_img_all = encode_images(model, preprocess, train_paths, device, batch_image)
        tr_ti_all = encode_texts(model, tokenizer, caps_id, device, batch_text)
        emb_cache.mkdir(parents=True, exist_ok=True)
        np.save(img_npy, tr_img_all)
        np.save(ti_npy, tr_ti_all)

    val_caps = {norm_caption(r["caption_id"]) for r in val_rows} | {
        norm_caption(r["caption_en"]) for r in val_rows
    }
    keep = np.array(
        [
            (norm_caption(r["caption_id"]) not in val_caps)
            and (norm_caption(r["caption_en"]) not in val_caps)
            for r in train_rows
        ]
    )
    tr_ti = tr_ti_all[keep]
    tr_img = tr_img_all[keep]
    groups = np.array([norm_caption(r["caption_id"]) for r, ok in zip(train_rows, keep) if ok])
    print(f"[INFO] Filter caption M2: {len(train_rows)} -> {int(keep.sum())} baris train bersih.")

    dim = int(tr_ti.shape[1])
    ckpt_dir = cache_dir / "repro_checkpoints_m2"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payloads: dict[int, bytes] = {}
    hashes: dict[int, str] = {}

    for seed in seeds:
        ckpt_file = ckpt_dir / f"projection_best_seed_{seed}.pt"
        if not ckpt_file.is_file():
            set_deterministic_seed(seed)
            rng = np.random.RandomState(seed)
            uniq = np.array(sorted(set(groups)))
            rng.shuffle(uniq)
            dev_keys = set(uniq[: max(1, int(len(uniq) * 0.15))])
            is_dev = np.array([g in dev_keys for g in groups])

            a_tr = torch.tensor(tr_ti[~is_dev], dtype=torch.float32, device="cpu")
            b_tr = torch.tensor(tr_img[~is_dev], dtype=torch.float32, device="cpu")
            a_dev = torch.tensor(tr_ti[is_dev], dtype=torch.float32, device="cpu")
            b_dev = torch.tensor(tr_img[is_dev], dtype=torch.float32, device="cpu")
            b_dev = b_dev / b_dev.norm(dim=-1, keepdim=True)

            proj = ProyeksiResidual(dim, zero_init=True).to("cpu")
            opt = torch.optim.Adam(proj.parameters(), lr=1e-3, weight_decay=1e-4)
            best_loss, best_state, bad_epochs, best_epoch = float("inf"), None, 0, 0

            for ep in range(100):
                proj.train()
                perm = torch.randperm(len(a_tr), device="cpu")
                for i in range(0, len(a_tr), 128):
                    idx = perm[i : i + 128]
                    g_batch = b_tr[idx] / b_tr[idx].norm(dim=-1, keepdim=True)
                    loss = _info_nce(proj(a_tr[idx]), g_batch, TEMPERATURE)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                proj.eval()
                with torch.no_grad():
                    dev_loss = float(_info_nce(proj(a_dev), b_dev, TEMPERATURE).item())
                if dev_loss < best_loss:
                    best_loss = dev_loss
                    best_state = {k: v.clone() for k, v in proj.state_dict().items()}
                    bad_epochs = 0
                    best_epoch = ep + 1
                else:
                    bad_epochs += 1
                if bad_epochs >= 10:
                    break

            torch.save(
                {
                    "format_version": 1,
                    "encoder": ENCODER_NAME,
                    "encoder_model": ENCODER_MODEL,
                    "encoder_pretrained": ENCODER_PRETRAINED,
                    "seed": seed,
                    "dim": dim,
                    "best_epoch": best_epoch,
                    "best_dev_loss": best_loss,
                    "source": "retrained_from_frozen_encoder_m2_protocol",
                    "state_dict": best_state,
                },
                ckpt_file,
            )
            print(
                f"[INFO] Seed {seed}: ProyeksiResidual selesai dilatih (best_epoch={best_epoch}, dev_loss={best_loss:.4f})"
            )
        else:
            print(f"[INFO] Memuat cache checkpoint reproduksi: {ckpt_file}")

        data = ckpt_file.read_bytes()
        payloads[seed] = data
        hashes[seed] = sha256_bytes(data)

    return payloads, hashes


@torch.inference_mode()
def apply_projection(base_text: np.ndarray, payload: bytes, expected_seed: int) -> np.ndarray:
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    expect = {
        "format_version": 1,
        "encoder": ENCODER_NAME,
        "encoder_model": ENCODER_MODEL,
        "encoder_pretrained": ENCODER_PRETRAINED,
        "seed": expected_seed,
        "dim": int(base_text.shape[1]),
    }
    if not isinstance(checkpoint, dict) or any(checkpoint.get(k) != v for k, v in expect.items()):
        raise ValueError(f"Metadata checkpoint proyeksi seed {expected_seed} tidak cocok.")
    proj = ProyeksiResidual(int(base_text.shape[1]))
    proj.load_state_dict(checkpoint["state_dict"], strict=True)
    proj.eval()
    return proj(torch.from_numpy(base_text).float()).numpy()


def build_submission(
    kueri: pd.DataFrame,
    galeri: pd.DataFrame,
    scores: np.ndarray,
    top_k: int,
) -> pd.DataFrame:
    """Bangun tabel pengajuan terurut deterministik dan validasi format LMS."""
    gallery_ids = galeri["image_id"].to_numpy()
    if scores.shape != (len(kueri), len(gallery_ids)) or not np.isfinite(scores).all():
        raise ValueError("Matriks skor tidak valid atau mengandung nilai non-finite.")
    if not (1 <= top_k <= len(gallery_ids)):
        raise ValueError(f"top_k harus berada di [1, {len(gallery_ids)}], ditemukan {top_k}.")

    rows = []
    for (_, q_row), score_row in zip(kueri.iterrows(), scores, strict=True):
        order = np.lexsort((gallery_ids, -score_row))[:top_k]
        for rank_idx, cand_pos in enumerate(order, start=1):
            rows.append(
                {
                    "arah": q_row["arah"],
                    "query_id": q_row["query_id"],
                    "rank": rank_idx,
                    "hasil_id": str(gallery_ids[cand_pos]),
                }
            )
    submission = pd.DataFrame(rows, columns=list(SUBMISSION_COLUMNS))

    # Validasi ketat sebelum ditulis
    expected_len = len(kueri) * top_k
    if len(submission) != expected_len:
        raise AssertionError(f"Jumlah baris {len(submission)} != {expected_len}.")
    if not submission["hasil_id"].isin(set(gallery_ids)).all():
        raise AssertionError("Terdapat hasil_id di luar galeri-test.csv.")
    ranks_per_q = submission.groupby("query_id")["rank"].apply(list)
    if not all(r == list(range(1, top_k + 1)) for r in ranks_per_q):
        raise AssertionError("Urutan rank per query_id tidak lengkap 1..top_k.")
    if submission.groupby("query_id")["hasil_id"].nunique().min() != top_k:
        raise AssertionError("Ditemukan hasil_id duplikat pada query_id yang sama.")
    return submission


def pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, default=ROOT / "bundle-test", help="Folder bundle-test.")
    parser.add_argument("--train-dir", type=Path, default=None, help="Folder bundle-mahasiswa (train.csv/val.csv/images).")
    parser.add_argument("--checkpoint-path", type=Path, default=None, help="Path .zip atau folder berisi projection_best_seed_*.pt M2.")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "results" / "m4" / "cache_test", help="Folder cache embedding test/train.")
    parser.add_argument("--output-csv", type=Path, default=ROOT / "results" / "m4" / "hasil_test_kelompok_03.csv", help="Path CSV hasil pengajuan.")
    parser.add_argument("--top-k", type=int, default=10, help="Jumlah peringkat teratas per query.")
    parser.add_argument("--seed-mode", choices=("ensemble", "seed42"), default="ensemble", help="Strategi seed ProyeksiResidual.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Perangkat inferensi.")
    parser.add_argument("--batch-image", type=int, default=16, help="Ukuran batch encode gambar.")
    parser.add_argument("--batch-text", type=int, default=32, help="Ukuran batch encode teks.")
    parser.add_argument("--allow-custom-checkpoint", action="store_true", help="Izinkan checkpoint tanpa mencocokkan hash resmi M2.")
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    galeri, kueri, test_img_paths = load_test_bundle(args.test_dir)
    seeds_used = SEEDS if args.seed_mode == "ensemble" else (42,)

    print(f"[INFO] Device: {device} | Galeri: {len(galeri)} gambar | Kueri: {len(kueri)} | Mode seed: {args.seed_mode}")
    print(f"[INFO] Memuat encoder beku {ENCODER_MODEL} ({ENCODER_PRETRAINED})...")
    tokenizer = open_clip.get_tokenizer(ENCODER_MODEL)
    model, _, preprocess = open_clip.create_model_and_transforms(ENCODER_MODEL, pretrained=ENCODER_PRETRAINED)
    model = model.to(device).eval().requires_grad_(False)

    # Cache embedding bundle-test agar eksekusi ulang cepat dan tetap deterministik
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    test_cache = args.cache_dir / "siglip2_bundle_test.npz"
    gal_sha = sha256_file(args.test_dir / "galeri-test.csv")
    q_sha = sha256_file(args.test_dir / "kueri-test.csv")
    if test_cache.is_file():
        npz = np.load(test_cache)
        if str(npz["gal_sha"]) == gal_sha and str(npz["q_sha"]) == q_sha:
            test_img_emb, test_q_emb = npz["img"], npz["txt"]
            print(f"[INFO] Memuat cache embedding bundle-test dari {test_cache}")
        else:
            test_img_emb = encode_images(model, preprocess, test_img_paths, device, args.batch_image)
            test_q_emb = encode_texts(model, tokenizer, kueri["teks"].tolist(), device, args.batch_text)
            np.savez(test_cache, img=test_img_emb, txt=test_q_emb, gal_sha=gal_sha, q_sha=q_sha)
    else:
        print(f"[INFO] Mengenkode {len(test_img_paths)} gambar dan {len(kueri)} query test...")
        test_img_emb = encode_images(model, preprocess, test_img_paths, device, args.batch_image)
        test_q_emb = encode_texts(model, tokenizer, kueri["teks"].tolist(), device, args.batch_text)
        np.savez(test_cache, img=test_img_emb, txt=test_q_emb, gal_sha=gal_sha, q_sha=q_sha)

    if args.checkpoint_path is not None:
        ckpt_source = "official_m2_checkpoint"
        payloads, ckpt_hashes = load_checkpoints_from_path(
            args.checkpoint_path, seeds_used, verify_official_hash=not args.allow_custom_checkpoint
        )
    else:
        train_dir = auto_detect_train_dir(args.train_dir)
        if train_dir is None:
            raise FileNotFoundError(
                "Checkpoint M2 tidak diberikan (--checkpoint-path) dan bundel train.csv/val.csv tidak ditemukan."
            )
        ckpt_source = "reproduced_from_train_m2_protocol"
        payloads, ckpt_hashes = reproduce_m2_checkpoints(
            model, preprocess, tokenizer, train_dir, args.cache_dir, seeds_used, device, args.batch_image, args.batch_text
        )

    score_matrices = []
    for seed in seeds_used:
        proj_q = apply_projection(test_q_emb, payloads[seed], seed)
        score_matrices.append(proj_q @ test_img_emb.T)
    final_scores = np.mean(score_matrices, axis=0)

    submission = build_submission(kueri, galeri, final_scores, args.top_k)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_csv.parent) as tmp_dir:
        tmp_csv = Path(tmp_dir) / args.output_csv.name
        submission.to_csv(tmp_csv, index=False, encoding="utf-8")
        tmp_csv.replace(args.output_csv)

    # Ringkasan top-1 untuk pemeriksaan format dan kewajaran manual tanpa tuning
    top1 = submission[submission["rank"] == 1].merge(kueri[["query_id", "teks"]], on="query_id", how="left")
    top1_scores = final_scores.max(axis=1)
    top1["top1_score"] = np.round(top1_scores, 4)
    top1_path = args.output_csv.parent / "ringkasan_top1_test_m4.csv"
    top1.to_csv(top1_path, index=False, encoding="utf-8")

    meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": f"{ENCODER_NAME} + ProyeksiResidual",
        "encoder_model": ENCODER_MODEL,
        "encoder_pretrained": ENCODER_PRETRAINED,
        "seed_mode": args.seed_mode,
        "seeds_used": list(seeds_used),
        "checkpoint_source": ckpt_source,
        "checkpoint_sha256": {str(k): v for k, v in ckpt_hashes.items()},
        "matches_official_m2_sha256": {
            str(k): (v == OFFICIAL_M2_SHA256.get(k)) for k, v in ckpt_hashes.items()
        },
        "galeri_test_csv_sha256": gal_sha,
        "kueri_test_csv_sha256": q_sha,
        "submission_csv_sha256": sha256_file(args.output_csv),
        "n_gallery": int(len(galeri)),
        "n_queries": int(len(kueri)),
        "top_k": int(args.top_k),
        "n_submission_rows": int(len(submission)),
        "device": str(device),
        "versions": {
            "open_clip_torch": pkg_version("open_clip_torch"),
            "torch": torch.__version__,
            "transformers": pkg_version("transformers"),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "attribution": ATTRIBUTION_NOTICE,
    }
    meta_path = args.output_csv.parent / "metadata_test_m4.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"[OK] File pengajuan disimpan: {args.output_csv} ({len(submission)} baris)")
    print(f"[OK] Ringkasan Top-1        : {top1_path}")
    print(f"[OK] Metadata reproduksi    : {meta_path}")


if __name__ == "__main__":
    main()
