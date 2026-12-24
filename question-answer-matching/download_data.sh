#!/usr/bin/env bash
# Download the Stack Exchange travel dump and extract data/Posts.xml
set -euo pipefail
cd "$(dirname "$0")"

URL=https://archive.org/download/stackexchange/travel.stackexchange.com.7z
ARCHIVE=data/travel.stackexchange.com.7z

mkdir -p data
curl -L --fail -o "$ARCHIVE" "$URL"

# macOS ships bsdtar, which can read 7z archives. On Linux, install p7zip-full.
if command -v 7z > /dev/null; then
    7z e -y -odata "$ARCHIVE" Posts.xml
elif command -v bsdtar > /dev/null; then
    bsdtar -xf "$ARCHIVE" -C data Posts.xml
else
    echo "Install 7z (e.g. sudo apt-get install p7zip-full) and run this script again." >&2
    exit 1
fi

rm "$ARCHIVE"
ls -lh data/Posts.xml
