"""Download the trained weights and word vectors listed in weights.sha256.

The files are served from the v1.0.0 tag and saved where each tutorial expects them.

    $ python scripts/download_weights.py --list
    $ python scripts/download_weights.py 4-neural-machine-translation/nmt
    $ python scripts/download_weights.py                # everything (1.3GB)
"""
import argparse
import hashlib
import os
import shutil
import urllib.request
from http.client import HTTPException
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).resolve().with_name('weights.sha256')
BASE_URL = 'https://github.com/lyeoni/nlp-tutorial/raw/v1.0.0/'
# Directory names in the v1.0.0 tag, before the tutorials were numbered.
TAG_DIRS = {
    '1-news-category-classification': 'news-category-classifcation',
    '3-question-answer-matching': 'question-answer-matching',
    '4-neural-machine-translation': 'neural-machine-translation',
}
TIMEOUT = 60 # seconds without any data

def read_manifest():
    lines = MANIFEST.read_text().splitlines()
    return [(path, sha256) for sha256, path in (line.split(maxsplit=1) for line in lines)]

def tag_path(path):
    directory, rest = path.split('/', 1)
    return TAG_DIRS[directory] + '/' + rest

def sha256sum(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as reader:
        for chunk in iter(lambda: reader.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()

def download(path, sha256):
    target = ROOT / path
    if target.exists():
        if sha256sum(target) == sha256:
            print('exists     ', path)
        else:
            # Do not overwrite weights that the user trained.
            print('kept (differs from v1.0.0, delete it to download the original)', path)
        return

    print('downloading', path)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name('{}.{}.part'.format(target.name, os.getpid())) # not shared with another run
    try:
        with urllib.request.urlopen(BASE_URL + tag_path(path), timeout=TIMEOUT) as response, open(part, 'wb') as writer:
            shutil.copyfileobj(response, writer)
        if sha256sum(part) != sha256:
            raise OSError('checksum mismatch')
        part.replace(target)
    finally:
        if part.exists():
            part.unlink()

def is_under(path, prefix):
    # Compare whole path parts, so baseline-Reverse does not match baseline-Reverse-Embeddings.
    prefix = PurePosixPath(prefix).parts
    return PurePosixPath(path).parts[:len(prefix)] == prefix

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Download trained weights and word vectors.')
    parser.add_argument('paths', nargs='*', default=['.'], help='download only these files or directories, relative to the repository root')
    parser.add_argument('--list', action='store_true', help='print the file paths and exit')
    args = parser.parse_args()

    manifest = read_manifest()
    for prefix in args.paths:
        if not prefix or not any(is_under(path, prefix) for path, _ in manifest):
            raise SystemExit("no files under: '{}'".format(prefix))

    failed = []
    for path, sha256 in manifest:
        if not any(is_under(path, prefix) for prefix in args.paths):
            continue
        if args.list:
            print(path)
            continue
        try:
            download(path, sha256)
        except (OSError, HTTPException) as e: # network error, timeout or checksum mismatch
            print('failed     ', path, '({})'.format(e))
            failed.append(path)
    if failed:
        raise SystemExit('{} file(s) failed. Run the same command again to retry.'.format(len(failed)))
