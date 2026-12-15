"""Download the landmark part of BSL-Static-48 (second, independent dataset) without the 9.9 GB of images.

BSL-Static-48 (Mendeley Data, doi:10.17632/ms5phkw8sr.2, CC BY 4.0): 48 static Bangla signs (38 letters,
10 digits) from 5 volunteers, with MediaPipe hand landmarks. The archive is one large zip; this script reads
its table of contents with HTTP range requests and extracts only the landmark arrays, metadata and reports
into data/bsl48/.

    python research/get_bsl48.py            # also: --list to only show the archive contents
"""
import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import common as c

URL = ("https://data.mendeley.com/public-files/datasets/ms5phkw8sr/files/"
       "ed395c50-51e4-4340-8a10-242ecc5212f4/file_downloaded")
OUT = c.ROOT / "data" / "bsl48"
WANT = ("02_Processed_Features_NPY/", "03_Metadata/", "04_Reports/", "README.md", "Bangla Sign Language Class Labels.pdf")
UA = {"User-Agent": "research-script/1.0"}


class HttpFile(io.RawIOBase):
    """Read-only, seekable file over HTTP range requests (enough for zipfile)."""

    def __init__(self, url):
        req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req) as r:
            self.url = r.geturl()                                   # final (redirected) address
            self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req) as r:
            data = r.read()
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true")
    args = p.parse_args(argv)
    z = zipfile.ZipFile(io.BufferedReader(HttpFile(URL), buffer_size=1 << 20))
    names = [i for i in z.infolist() if not i.is_dir()]
    if args.list:
        for i in names:
            if not i.filename.lower().endswith((".jpg", ".jpeg", ".png")):
                print(f"{i.file_size:>12,}  {i.filename}")
        print(f"{len(names)} files, {sum(i.file_size for i in names) / 1e9:.1f} GB")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    for i in names:
        rel = i.filename.split("/", 1)[-1] if "/" in i.filename else i.filename
        if not any(rel.startswith(w) for w in WANT) or ".." in rel:
            continue
        dest = OUT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(z.read(i))
        c.log(f"bsl48: {rel} ({i.file_size:,} bytes)")
    c.log(f"bsl48: saved to {OUT}")


if __name__ == "__main__":
    main()
