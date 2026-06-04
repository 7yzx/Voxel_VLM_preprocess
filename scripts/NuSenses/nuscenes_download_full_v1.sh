#!/usr/bin/env bash
set -euo pipefail

# One-shot downloader for nuScenes v1.0 assets.
# Download nuScenes v1.0 core datasets only:
# - trainval
# - test
# - mini
#
# Usage:
#   bash download_nuscenes_full_v1.sh
#   bash download_nuscenes_full_v1.sh --output ../data/
#
# Notes:
# - This script uses official nuScenes storage hosts / filenames.
# - It downloads very large files. Make sure you have enough disk space.

OUTPUT_DIR="${PWD}/downloads/nuscenes_v1_full"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '1,40p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

mkdir -p "$OUTPUT_DIR"
cd "$OUTPUT_DIR"

META_BASE="https://d36yt3mvayqw5m.cloudfront.net/public/v1.0"
BLOB_BASE="https://motional-nuscenes.s3.amazonaws.com/public/v1.0"
DATA_BASE="https://www.nuscenes.org/data"

CORE_URLS=(
  "${META_BASE}/v1.0-trainval_meta.tgz"
  "${BLOB_BASE}/v1.0-trainval01_blobs.tgz"
  "${BLOB_BASE}/v1.0-trainval02_blobs.tgz"
  "${BLOB_BASE}/v1.0-trainval03_blobs.tgz"
  "${BLOB_BASE}/v1.0-trainval04_blobs.tgz"
  "${BLOB_BASE}/v1.0-trainval05_blobs.tgz"
  "${BLOB_BASE}/v1.0-trainval06_blobs.tgz"
  "${BLOB_BASE}/v1.0-trainval07_blobs.tgz"
  "${BLOB_BASE}/v1.0-trainval08_blobs.tgz"
  "${BLOB_BASE}/v1.0-trainval09_blobs.tgz"
  "${BLOB_BASE}/v1.0-trainval10_blobs.tgz"
  "${META_BASE}/v1.0-test_meta.tgz"
  "${BLOB_BASE}/v1.0-test_blobs.tgz"
  "${DATA_BASE}/v1.0-mini.tgz"
)

download_one() {
  local url="$1"
  local name
  name="$(basename "$url")"

  if [[ -f "$name" ]]; then
    echo "[skip] $name already exists"
    return 0
  fi

  echo "[downloading] $name"
  if command -v aria2c >/dev/null 2>&1; then
    aria2c -c -x 16 -s 16 -k 1M -o "$name" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -c -O "$name" "$url"
  else
    curl -L --fail --retry 5 --continue-at - -o "$name" "$url"
  fi
}

extract_one() {
  local name="$1"
  echo "[extracting] $name"

  case "$name" in
    *.tgz|*.tar.gz)
      tar -xzf "$name"
      ;;
    *.tar)
      tar -xf "$name"
      ;;
    *.zip)
      unzip -o "$name"
      ;;
    *)
      echo "[warn] no extractor configured for $name"
      ;;
  esac
}

echo "Output directory: $OUTPUT_DIR"
echo "Downloading core nuScenes v1.0 files..."
for url in "${CORE_URLS[@]}"; do
  download_one "$url"
done

echo "Extracting core nuScenes v1.0 files..."
for url in "${CORE_URLS[@]}"; do
  extract_one "$(basename "$url")"
done

cat <<EOF

Done.

Core files downloaded:
- v1.0-trainval_meta.tgz
- v1.0-trainval01..10_blobs.tgz
- v1.0-test_meta.tgz
- v1.0-test_blobs.tgz
- v1.0-mini.tgz

Archives were also extracted in place under:
$OUTPUT_DIR

Official page:
https://www.nuscenes.org/download
EOF
