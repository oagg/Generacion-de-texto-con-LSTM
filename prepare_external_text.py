"""Prepare a documented public-domain excerpt, never silently normalize input.

Only the preparation step performs these explicit transformations; evaluate.py
always scores the exact supplied UTF-8 text and rejects unknown characters.
"""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

SOURCE_URL = "https://www.gutenberg.org/cache/epub/18005/pg18005.txt"
SOURCE_SHA256 = "c42f30054c6389bcbb4a3a77de391571837f882ab198d77735551da726150450"
START_MARKER = "Por más que el jinete"


def prepare(raw):
    actual_hash = hashlib.sha256(raw).hexdigest()
    if actual_hash != SOURCE_SHA256:
        raise ValueError("The downloaded edition changed; review provenance before changing its expected SHA256")
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    start = text.index(START_MARKER)
    raw_excerpt = text[start:start+6000]
    # Gutenberg underscores mark italics, not letters in the narrative.
    normalized = raw_excerpt.replace("_", "")
    provenance = {
        "title": "Los pazos de Ulloa",
        "author": "Emilia Pardo Bazán",
        "original_publication": 1886,
        "source_page": "https://www.gutenberg.org/ebooks/18005",
        "source_url": SOURCE_URL,
        "source_sha256": actual_hash,
        "copyright_status_at_source": "Public domain in the USA",
        "selection": "First 6000 Unicode characters starting at the opening narrative marker",
        "start_marker": START_MARKER,
        "transformations": {
            "decode": "UTF-8 with optional BOM",
            "newlines": "CRLF/CR normalized to LF before excerpt selection",
            "gutenberg_italic_underscores_removed": raw_excerpt.count("_"),
        },
        "raw_excerpt_characters": len(raw_excerpt),
        "normalized_characters": len(normalized),
        "normalized_sha256": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
        "scope": "One fixed opening excerpt, chosen before scoring; not a broad Spanish benchmark.",
    }
    return normalized, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/external/ulloa.txt")
    parser.add_argument("--source-file", help="Optional previously downloaded original file; hash is still checked")
    args = parser.parse_args()
    output = Path(args.output)
    manifest = output.with_suffix(".provenance.json")
    if output.exists() or manifest.exists():
        parser.error("Output exists; choose a new --output filename")
    if args.source_file:
        raw = Path(args.source_file).read_bytes()
    else:
        request = Request(SOURCE_URL, headers={"User-Agent": "Character LSTM academic evaluation"})
        with urlopen(request, timeout=30) as response:
            raw = response.read()
    text, provenance = prepare(raw)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        stream.write(text)
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump(provenance, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Prepared {len(text)} characters in {output}; provenance in {manifest}")


if __name__ == "__main__":
    main()
