"""Download the UCI SMS Spam Collection into data/raw/.

Run from the repository root:
    uv run python scripts/download_data.py

Uses only the standard library, so it works before any packages are installed.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
TARGET = RAW_DIR / "SMSSpamCollection"


def main() -> None:
    if TARGET.exists():
        print(f"Already downloaded: {TARGET}")
        return

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))

    # The zip holds two files: the data (tab-separated, no header) and a readme.
    TARGET.write_bytes(archive.read("SMSSpamCollection"))
    (RAW_DIR / "readme.txt").write_bytes(archive.read("readme"))

    lines = TARGET.read_text(encoding="utf-8").splitlines()
    print(f"Saved {len(lines)} messages to {TARGET}")


if __name__ == "__main__":
    main()
