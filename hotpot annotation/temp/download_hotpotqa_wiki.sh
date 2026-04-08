#!/usr/bin/env bash
set -euo pipefail

URL="https://nlp.stanford.edu/projects/hotpotqa/enwiki-20171001-pages-meta-current-withlinks-processed.tar.bz2"
OUT_DIR="${1:-./hotpotqa_wiki}"
FNAME="$(basename "$URL")"
DEST="$OUT_DIR/$FNAME"

mkdir -p "$OUT_DIR"
cd "$OUT_DIR"

echo "[1/3] Downloading: $URL"
# Prefer aria2c if available (fast + resume), else curl/wget
if command -v aria2c >/dev/null 2>&1; then
  aria2c -x 16 -s 16 -c -o "$FNAME" "$URL"
elif command -v curl >/dev/null 2>&1; then
  curl -L --fail --retry 5 --retry-delay 2 -C - -o "$FNAME" "$URL"
elif command -v wget >/dev/null 2>&1; then
  wget -c -O "$FNAME" "$URL"
else
  echo "Error: need aria2c, curl, or wget installed." >&2
  exit 1
fi

echo "[2/3] Basic sanity check"
ls -lh "$FNAME"
# Optional: quick file header check (should be bzip2)
file "$FNAME" || true

echo "[3/3] Extracting (this can take a while + lots of disk)"
# Extract into OUT_DIR (creates files/folders as packaged)
tar -xvjf "$FNAME"

echo "Done. Downloaded to: $DEST"
echo "Extracted under: $OUT_DIR"
