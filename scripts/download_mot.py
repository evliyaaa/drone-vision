"""Download and unpack VisDrone2019-MOT-val (1.48 GB) from the official Google Drive link.

Example:
    python scripts/download_mot.py --out datasets/VisDrone-MOT
Result: datasets/VisDrone-MOT/val/sequences/<seq>/*.jpg and .../val/annotations/<seq>.txt

Google Drive often blocks scripted downloads of popular files ("too many users have viewed or
downloaded this file recently"). Then get the zip by hand and pass it with --zip (see the
instructions the script prints).
"""

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

MOT_VAL_FILE_ID = "1rqnKe9IgU_crMaxRoel9_nuUsMEBBVQu"
MOT_VAL_URL = f"https://drive.google.com/file/d/{MOT_VAL_FILE_ID}/view"


def manual_instructions(zip_path: Path) -> str:
    return (
        "\nCould not download VisDrone2019-MOT-val.zip automatically (Google Drive quota or block).\n"
        "Get it by hand, then run this cell again:\n"
        f"  1. Open {MOT_VAL_URL}\n"
        "  2. Colab: in that Google Drive page, use 'Make a copy' (or Download, then upload to your Drive).\n"
        "     Laptop: just Download it.\n"
        f"  3. Put the file at: {zip_path}\n"
        "     (on Colab that is My Drive/drone-vision/data/VisDrone2019-MOT-val.zip; rename 'Copy of ...').\n"
    )


def find_split_dir(root: Path) -> Path | None:
    """The folder that holds sequences/ (and annotations/), at any depth below root."""
    hits = sorted(p.parent for p in root.rglob("sequences") if p.is_dir() and any(p.iterdir()))
    return min(hits, key=lambda p: len(p.parts)) if hits else None


def count_sequences(split: Path) -> list[str]:
    seq_dir = split / "sequences"
    return sorted(d.name for d in seq_dir.iterdir() if d.is_dir()) if seq_dir.exists() else []


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="datasets/VisDrone-MOT")
    p.add_argument("--zip", default=None,
                   help="Where to keep the downloaded zip (default: inside --out). Point it at Google Drive on "
                        "Colab so later sessions skip the Google Drive quota-limited download.")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    zip_path = Path(args.zip) if args.zip else out / "VisDrone2019-MOT-val.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    target = out / "val"
    if count_sequences(target):
        print(f"Already extracted: {len(count_sequences(target))} sequences in {target / 'sequences'}")
        return

    if zip_path.exists() and not zipfile.is_zipfile(zip_path):
        print(f"{zip_path} is not a valid zip (probably a Google Drive warning page); deleting it.")
        zip_path.unlink()
    if not zip_path.exists():
        import gdown

        tmp = zip_path.with_suffix(".part")
        try:
            gdown.download(id=MOT_VAL_FILE_ID, output=str(tmp), quiet=False)
        except Exception as e:  # noqa: BLE001 - gdown raises different errors per version
            print(f"gdown failed: {e}")
        if not tmp.exists() or not zipfile.is_zipfile(tmp):
            tmp.unlink(missing_ok=True)
            sys.exit(manual_instructions(zip_path))
        tmp.replace(zip_path)

    print(f"Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out)

    # Normalise to <out>/val/{sequences,annotations}
    split = find_split_dir(out)
    if split is None:
        sys.exit(f"No 'sequences' folder found after extracting {zip_path}; look inside {out}")
    if split.resolve() != target.resolve():
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(split), str(target))
    seqs = count_sequences(target)
    if not seqs:
        sys.exit(f"No sequences in {target / 'sequences'}")
    print(f"{len(seqs)} sequences in {target / 'sequences'}:")
    for s in seqs:
        n_ann = (target / "annotations" / f"{s}.txt").exists()
        print("  ", s, len(list((target / "sequences" / s).glob("*.jpg"))), "frames",
              "" if n_ann else "(no annotation file!)")


if __name__ == "__main__":
    main()
