import hashlib
import shutil
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

from ufal.morphodita import Tagger


MODEL_INFO = {
    "model_name": "czech-morfflex2.1-pdtc2.0-250909",
    "inner_zip_filename": "czech-morfflex2.1-pdtc2.0-250909.zip",
    "download_url": (
        "https://lindat.mff.cuni.cz/repository/server/api/core/items/"
        "b8d0662a-3731-4b3d-9ffb-ceddb001d49f/allzip?handleId=11234/1-5985"
    ),
    "expected_inner_zip_md5": "6d4a664404947ef33083076845db7655",
    "preferred_tagger_name": "czech-morfflex2.1-pdtc2.0-250909.tagger",
    "citation": (
        "Straka, Milan and Straková, Jana, 2025, "
        "Czech Models (MorfFlex CZ 2.1 + PDT-C 2.0) for MorphoDiTa 250909, "
        "LINDAT/CLARIAH-CZ digital library at the Institute of Formal and Applied "
        "Linguistics (ÚFAL), http://hdl.handle.net/11234/1-5985."
    ),
    "license": "CC BY-NC-SA 4.0",
}


def md5sum(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def print_model_attribution() -> None:
    print("Using Czech MorphoDiTa model:")
    print(f"  {MODEL_INFO['model_name']}")
    print(f"License: {MODEL_INFO['license']}")
    print("Attribution:")
    print(f"  {MODEL_INFO['citation']}")


def find_tagger_file(root: Path) -> Path | None:
    preferred = list(root.rglob(MODEL_INFO["preferred_tagger_name"]))
    if preferred:
        return preferred[0]

    any_tagger = list(root.rglob("*.tagger"))
    return any_tagger[0] if any_tagger else None


def verify_tagger_loads(tagger_path: Path) -> None:
    tagger = Tagger.load(str(tagger_path))
    if not tagger:
        raise RuntimeError(f"Tagger.load failed for: {tagger_path}")


def extract_zip(zip_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)


def cleanup_path(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def resolve_real_model_zip(
    downloaded_bundle_path: Path,
    temp_dir: Path,
) -> Path:
    """
    Returns a path to the real model zip.
    If the downloaded file is already the real model zip, returns it.
    Otherwise extracts the outer bundle into temp_dir and returns the inner zip path.
    """
    expected_md5 = MODEL_INFO["expected_inner_zip_md5"]

    if md5sum(downloaded_bundle_path) == expected_md5:
        return downloaded_bundle_path

    outer_extract_dir = temp_dir / "outer_zip_contents"
    cleanup_path(outer_extract_dir)
    extract_zip(downloaded_bundle_path, outer_extract_dir)

    candidates = list(outer_extract_dir.rglob(MODEL_INFO["inner_zip_filename"]))
    if not candidates:
        raise RuntimeError(
            "Downloaded archive did not match expected MD5 and does not contain "
            f"{MODEL_INFO['inner_zip_filename']} inside."
        )

    inner_zip = candidates[0]
    actual_inner_md5 = md5sum(inner_zip)
    if actual_inner_md5 != expected_md5:
        raise RuntimeError(
            f"Inner model zip MD5 mismatch: expected {expected_md5}, got {actual_inner_md5}"
        )

    return inner_zip


def ensure_czech_model(
    models_dir: str | Path = "models",
    force_redownload: bool = False,
    keep_model_zip: bool = False,
) -> Path:
    """
    Ensures the Czech MorphoDiTa model is present and loadable.

    Keeps only:
      - models/<model_name>/... extracted model files
      - optionally models/<inner_zip_filename> if keep_model_zip=True

    Cleans temporary files automatically.
    """
    print_model_attribution()

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    extracted_model_dir = models_dir / MODEL_INFO["model_name"]
    temp_dir = models_dir / ".tmp_morphodita"
    bundle_download_path = temp_dir / "downloaded_model_bundle.zip"
    cached_inner_zip_path = models_dir / MODEL_INFO["inner_zip_filename"]

    # Fast path
    if not force_redownload and extracted_model_dir.exists():
        existing_tagger = find_tagger_file(extracted_model_dir)
        if existing_tagger is not None:
            verify_tagger_loads(existing_tagger)
            return existing_tagger

    if force_redownload:
        cleanup_path(extracted_model_dir)
        cleanup_path(cached_inner_zip_path)
        cleanup_path(temp_dir)

    temp_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Reuse cached real model zip if requested and available
        if keep_model_zip and cached_inner_zip_path.exists():
            if md5sum(cached_inner_zip_path) != MODEL_INFO["expected_inner_zip_md5"]:
                cleanup_path(cached_inner_zip_path)
            else:
                real_model_zip = cached_inner_zip_path
        else:
            print("Downloading Czech MorphoDiTa model bundle...")
            urlretrieve(MODEL_INFO["download_url"], bundle_download_path)

            real_model_zip = resolve_real_model_zip(bundle_download_path, temp_dir)

            if keep_model_zip and real_model_zip != cached_inner_zip_path:
                shutil.copy2(real_model_zip, cached_inner_zip_path)
                real_model_zip = cached_inner_zip_path

        # Clean old extracted version before re-extracting
        cleanup_path(extracted_model_dir)
        extracted_model_dir.mkdir(parents=True, exist_ok=True)

        print(f"Extracting model zip: {real_model_zip.name}")
        extract_zip(real_model_zip, extracted_model_dir)

        tagger_path = find_tagger_file(extracted_model_dir)
        if tagger_path is None:
            raise RuntimeError(f"No .tagger file found under {extracted_model_dir}")

        verify_tagger_loads(tagger_path)
        return tagger_path

    finally:
        # Always clean temp files
        cleanup_path(temp_dir)

        # Remove cached zip unless explicitly requested
        if not keep_model_zip:
            cleanup_path(cached_inner_zip_path)


def get_local_tagger(
    models_dir: str | Path = "models",
    force_redownload: bool = False,
    keep_model_zip: bool = False,
) -> Tagger:
    tagger_path = ensure_czech_model(
        models_dir=models_dir,
        force_redownload=force_redownload,
        keep_model_zip=keep_model_zip,
    )
    tagger = Tagger.load(str(tagger_path))
    if not tagger:
        raise RuntimeError(f"Failed to load MorphoDiTa tagger from {tagger_path}")
    return tagger


if __name__ == "__main__":
    print_model_attribution()
    try:
        tagger_path = ensure_czech_model(
            models_dir="models",
            force_redownload=False,
            keep_model_zip=False,   # set True if you want to cache the inner zip
        )
        print(f"\nModel ready: {tagger_path}")
    except Exception as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)
