#!/usr/bin/env bash
set -euo pipefail
mode=${1:-val}
if [[ "$mode" != val && "$mode" != train ]]; then
    echo "Usage: bash scripts/download_coco.sh [val|train]" >&2
    exit 2
fi
root=${COCO_ROOT:-data/coco}
mkdir -p "$root/archives"
archive() {
    local url=$1
    local name=${url##*/}
    local path="$root/archives/$name"
    if [[ ! -f "$path" ]]; then
        curl --fail --location --retry 3 --continue-at - --output "$path.part" "$url"
        unzip -tq "$path.part"
        mv "$path.part" "$path"
    fi
    unzip -oq "$path" -d "$root"
}
archive https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip
archive https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip
if [[ "$mode" == train ]]; then
    archive https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip
fi
