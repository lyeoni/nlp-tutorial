"""Download the trained weights and word vectors listed in weights.sha256.

The files are served from the v1.0.0 tag and saved to their original paths.

    $ python download_weights.py --list
    $ python download_weights.py neural-machine-translation/nmt
    $ python download_weights.py                # everything (1.3GB)
"""
import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE_URL = 'https://github.com/lyeoni/nlp-tutorial/raw/v1.0.0/'

def read_manifest():
    lines = (ROOT / 'weights.sha256').read_text().splitlines()
    return [(path, sha256) for sha256, path in (line.split(maxsplit=1) for line in lines)]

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
            print('kept (differs from v1.0.0)', path)
        return

    print('downloading', path)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + '.part')
    with urllib.request.urlopen(BASE_URL + path) as response, open(part, 'wb') as writer:
        shutil.copyfileobj(response, writer)
    if sha256sum(part) != sha256:
        part.unlink()
        raise SystemExit('checksum mismatch: ' + path)
    part.replace(target)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Download trained weights and word vectors.')
    parser.add_argument('prefix', nargs='?', default='', help='download only the files under this path')
    parser.add_argument('--list', action='store_true', help='print the file paths and exit')
    args = parser.parse_args()

    files = [(path, sha256) for path, sha256 in read_manifest() if path.startswith(args.prefix)]
    if not files:
        raise SystemExit('no files under: ' + args.prefix)
    for path, sha256 in files:
        if args.list:
            print(path)
        else:
            download(path, sha256)
