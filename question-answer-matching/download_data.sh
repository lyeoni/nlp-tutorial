#!/usr/bin/env bash
# Download the Stack Exchange travel dump and extract data/Posts.xml
set -euo pipefail
cd "$(dirname "$0")"

URL=https://archive.org/download/stackexchange/travel.stackexchange.com.7z
ARCHIVE=data/travel.stackexchange.com.7z

if [ -f data/Posts.xml ]; then
    echo "data/Posts.xml already exists. Delete it to download again."
    exit 0
fi

# macOS ships bsdtar, which can read 7z archives. On Linux, install p7zip-full.
if ! command -v 7z > /dev/null && ! command -v bsdtar > /dev/null; then
    echo "Install 7z (e.g. sudo apt-get install p7zip-full) and run this script again." >&2
    exit 1
fi

# Extract to a temporary folder first, so an interrupted run does not leave a partial file.
mkdir -p data/posts.tmp
curl -L --fail --retry 3 -o "$ARCHIVE" "$URL"
if command -v 7z > /dev/null; then
    7z e -y -odata/posts.tmp "$ARCHIVE" Posts.xml
else
    bsdtar -xf "$ARCHIVE" -C data/posts.tmp Posts.xml
fi
mv data/posts.tmp/Posts.xml data/Posts.xml

rmdir data/posts.tmp
rm "$ARCHIVE"
ls -lh data/Posts.xml
