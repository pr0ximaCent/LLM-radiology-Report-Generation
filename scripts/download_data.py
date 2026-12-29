"""Download the IU X-Ray data into data/iu-xray.

python scripts/download_data.py --text-only     # reports only, about 1 MB
python scripts/download_data.py --studies 60    # reports plus images of the first 60 studies
python scripts/download_data.py                 # everything, about 14 GB

No Kaggle account needed. If it fails, download it by hand from
https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university
"""

import argparse
import sys
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rrg.data import load_studies  # noqa: E402

URL = "https://www.kaggle.com/api/v1/datasets/download/raddar/chest-xrays-indiana-university"
TARGET = ROOT / "data" / "iu-xray"


def fetch(remote, target):
    """Download one file. Kaggle sends some of them zipped."""
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    urllib.request.urlretrieve(URL + "/" + urllib.parse.quote(remote, safe=""), part)
    if zipfile.is_zipfile(part):
        with zipfile.ZipFile(part) as z:
            target.write_bytes(z.read(z.namelist()[0]))
        part.unlink()
    else:
        part.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--studies", type=int, default=None)
    a = parser.parse_args()
    if a.text_only or a.studies:
        for name in ("indiana_reports.csv", "indiana_projections.csv"):
            fetch(name, TARGET / name)
        table = load_studies(TARGET, need_images=False)
        print(f"{len(table)} usable frontal studies")
        if a.studies:
            files = table["filename"].head(a.studies)
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(lambda f: fetch(f"images/images_normalized/{f}",
                                              TARGET / "images" / "images_normalized" / f), files))
            print(f"{len(files)} images downloaded")
        return
    TARGET.mkdir(parents=True, exist_ok=True)
    archive = TARGET.parent / "iu-xray.zip"
    print("downloading about 14 GB ...")
    urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(TARGET)
    archive.unlink()


if __name__ == "__main__":
    main()
