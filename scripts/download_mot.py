"""Download and unpack VisDrone2019-MOT-val (1.48 GB) from the official Google Drive link.

Example:
    python scripts/download_mot.py --out datasets/VisDrone-MOT
Result: datasets/VisDrone-MOT/val/sequences/<seq>/*.jpg and .../val/annotations/<seq>.txt

If Google Drive blocks the download (quota), download it in a browser from
https://github.com/VisDrone/VisDrone-Dataset and unzip it to the same folder.
"""

import argparse
import shutil
import zipfile
from pathlib import Path

import gdown

MOT_VAL_FILE_ID = "1rqnKe9IgU_crMaxRoel9_nuUsMEBBVQu"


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
    if (out / "val" / "sequences").exists():
        print(f"Already extracted: {out / 'val'}")
        return
    if not zip_path.exists():
        tmp = zip_path.with_suffix(".part")
        gdown.download(id=MOT_VAL_FILE_ID, output=str(tmp), quiet=False)
        tmp.replace(zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out)

    # Normalise to <out>/val/{sequences,annotations}
    extracted = next((d for d in out.iterdir() if d.is_dir() and (d / "sequences").exists()), None)
    if extracted is None:
        raise SystemExit("Unexpected archive layout; look inside " + str(out))
    target = out / "val"
    if extracted != target:
        if target.exists():
            shutil.rmtree(target)
        extracted.rename(target)
    seqs = sorted(d.name for d in (target / "sequences").iterdir() if d.is_dir())
    print(f"{len(seqs)} sequences in {target / 'sequences'}:")
    for s in seqs:
        print("  ", s, len(list((target / "sequences" / s).glob("*.jpg"))), "frames")


if __name__ == "__main__":
    main()
