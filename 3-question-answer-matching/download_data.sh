#!/usr/bin/env bash
# Download the Stack Exchange travel dump and extract data/Posts.xml
set -euo pipefail
cd "$(dirname "$0")"

URL=https://archive.org/download/stackexchange/travel.stackexchange.com.7z

# Older checkouts can hold a Git LFS pointer instead of the data, so check the content.
if grep -q -m 1 '<row ' data/Posts.xml 2> /dev/null; then
    echo "data/Posts.xml already exists. Delete it to download again."
    exit 0
fi

# macOS ships bsdtar, which can read 7z archives. On Linux, install p7zip-full.
if ! command -v 7z > /dev/null && ! command -v bsdtar > /dev/null; then
    echo "Install 7z (e.g. sudo apt-get install p7zip-full) and run this script again." >&2
    exit 1
fi

# Work in a temporary folder, so an interrupted run does not leave a partial Posts.xml.
mkdir -p data
TMP=$(mktemp -d data/tmp.XXXXXX)
trap 'rm -rf "$TMP"' EXIT

curl -L --fail --retry 3 -o "$TMP/travel.7z" "$URL"
if command -v 7z > /dev/null; then
    7z e -y -o"$TMP" "$TMP/travel.7z" Posts.xml
else
    bsdtar -xf "$TMP/travel.7z" -C "$TMP" Posts.xml
fi
mv "$TMP/Posts.xml" data/Posts.xml
ls -lh data/Posts.xml
