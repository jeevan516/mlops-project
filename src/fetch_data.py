"""Download the NYC TLC month used for training and check it against the DVC md5.

DVC tracks the file (data/*.parquet.dvc) but this repo has no DVC remote, so CI
and fresh clones get the same public file from the TLC and verify the hash.
"""

import hashlib
import re
import sys
from urllib.request import urlretrieve

from src.config import DATA_DVC_PATH, DATA_PATH, DATA_URL


def md5_of(path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_md5() -> str:
    match = re.search(r"md5:\s*([0-9a-f]{32})", DATA_DVC_PATH.read_text())
    if not match:
        raise ValueError(f"No md5 found in {DATA_DVC_PATH}")
    return match.group(1)


def fetch_data() -> None:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(exist_ok=True)
        print(f"Downloading {DATA_URL}")
        urlretrieve(DATA_URL, DATA_PATH)
    actual, expected = md5_of(DATA_PATH), expected_md5()
    if actual != expected:
        sys.exit(f"md5 mismatch for {DATA_PATH.name}: got {actual}, DVC has {expected}")
    print(f"{DATA_PATH.name} ok (md5 {actual})")


if __name__ == "__main__":
    fetch_data()
