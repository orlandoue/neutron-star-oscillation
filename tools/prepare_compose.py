"""Fetch the four CompOSE archives into a private input directory and verify the pinned snapshots."""
import argparse
import hashlib
from pathlib import Path
import shutil
import urllib.request
import zipfile

TABLES = {
    'sfho': ('3D/Hempel_SchaffnerBielich/sfho_compose', 'e72da328e7f51c2f499336baea394a6bdba1f639ac6db0fe6e01b48403d9e02a'),
    'dd2': ('3D/Hempel_SchaffnerBielich/hs_dd2_compose', '46cea8c8da120cc858f0a2f6b56a43573098b72b2957ad370681bca05e3053bf'),
    '3D': ('3D/Togashi', '3d7fcfcd4ff02db10ddfdf449d388ea0cd20f051fdf963ede503c385d5a5dd92'),
    'T0': ('2D/T0/Togashi', '1673324ea2d5f0eca09102f42dcae1261970e54070c4f173ca27fcf32fa391b8'),
}

def digest(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1048576), b''):
        h.update(chunk)
    return h.hexdigest()

def prepare(root, offline):
    for name, (folder, expected) in TABLES.items():
        target = root/name
        target.mkdir(exist_ok=True, parents=True)
        archive = target/'eos.zip'
        url = 'https://compose.obspm.fr/download/'+folder+'/with_electrons/eos.zip'
        if not archive.exists() and not offline:
            part = target/'eos.zip.part'
            with urllib.request.urlopen(url, timeout=180) as remote, part.open('wb') as f:
                shutil.copyfileobj(remote, f)
            with part.open('rb') as f:
                if digest(f) != expected:
                    raise ValueError(f'Unrecognised download at {url}. Check version before use.')
            part.rename(archive)
        with archive.open('rb') as f:
            if digest(f) != expected:
                raise ValueError(f'Unexpected archive {archive}')
        print(name, expected, url, flush=True)
        with zipfile.ZipFile(archive) as z:
            entries = ['eos.nb', 'eos.t', 'eos.yq', 'eos.thermo', 'eos.compo']
            if name in ('sfho', 'dd2'):
                entries.append('eos.micro')
            for key in entries:
                file = target/key
                with z.open(key) as source:
                    check = digest(source)
                if not file.exists() and not offline:
                    with z.open(key) as source, file.open('xb') as out:
                        shutil.copyfileobj(source, out)
                if file.exists():
                    with file.open('rb') as f:
                        if digest(f) != check:
                            raise ValueError(f'Extracted file differs from archive: {file}')
                elif key != 'eos.micro':
                    raise FileNotFoundError(file)
                print(name, key, check)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--offline', action='store_true', help='Validate existing files only')
    args = parser.parse_args()
    prepare(args.root, args.offline)
