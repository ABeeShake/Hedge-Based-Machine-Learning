#!/usr/bin/env python3
"""inspect_source_zips.py -- describe the structure of the original AZT1D / BrisT1D downloads.

Read-only helper for plan Section 10.1 (reconciliation of the MetaboNet releases with the original
source files). It computes no forecast or reconciliation result: it only lists the files inside each
.zip (including nested .zip files), with sizes and SHA-256, and prints the header and the first rows of
each delimited text file so that the reconciliation parser can be written for the actual layout.

Usage (from the HedgeProject root):
  python3 tools/inspect_source_zips.py azt1d brist1d > source_zip_inspection.txt
"""
import hashlib
import io
import os
import sys
import zipfile

TEXT_EXT = (".csv", ".txt", ".tsv", ".json", ".xml", ".md")
MAX_TEXT_FILES = 12          # per zip: how many text files to preview in full
N_ROWS = 4


def sha(b):
    return hashlib.sha256(b).hexdigest()[:16]


def preview(name, data, out):
    try:
        text = data.decode("utf-8-sig", errors="replace")
    except Exception as e:  # noqa: BLE001
        out.write(f"      (cannot decode: {e})\n")
        return
    lines = text.splitlines()
    out.write(f"      lines: {len(lines)}\n")
    for ln in lines[:N_ROWS + 1]:
        out.write("      | " + ln[:300] + "\n")
    if len(lines) > N_ROWS + 1:
        out.write("      | ...\n      | " + lines[-1][:300] + "\n")


def walk(zf, label, out, depth=0):
    infos = [i for i in zf.infolist() if not i.is_dir()]
    out.write(f"{'  ' * depth}ZIP {label}: {len(infos)} files\n")
    shown = 0
    by_ext = {}
    for i in infos:
        by_ext.setdefault(os.path.splitext(i.filename)[1].lower(), 0)
        by_ext[os.path.splitext(i.filename)[1].lower()] += 1
    out.write(f"{'  ' * depth}  extensions: {by_ext}\n")
    for i in infos:
        data = zf.read(i)
        out.write(f"{'  ' * depth}  - {i.filename}  {i.file_size} bytes  sha256:{sha(data)}\n")
        low = i.filename.lower()
        if low.endswith(".zip"):
            try:
                walk(zipfile.ZipFile(io.BytesIO(data)), i.filename, out, depth + 2)
            except zipfile.BadZipFile:
                out.write(f"{'  ' * depth}    (bad nested zip)\n")
        elif low.endswith(TEXT_EXT) and (shown < MAX_TEXT_FILES or "cgm" in low or "glucose" in low):
            preview(i.filename, data, out)
            shown += 1


def main():
    dirs = sys.argv[1:] or ["azt1d", "brist1d"]
    out = sys.stdout
    for d in dirs:
        zips = sorted(f for f in os.listdir(d) if f.lower().endswith(".zip"))
        out.write(f"=== {d}/: {len(zips)} zip file(s)\n")
        for z in zips:
            p = os.path.join(d, z)
            with open(p, "rb") as fh:
                out.write(f"{z}: {os.path.getsize(p)} bytes, sha256 {hashlib.sha256(fh.read()).hexdigest()}\n")
            walk(zipfile.ZipFile(p), z, out)
        out.write("\n")


if __name__ == "__main__":
    main()
