"""Download, verify and unpack the raw datasets into data/raw and data/extracted.

    python code/get_data.py            # everything the paper uses (about 235 MB)
    python code/get_data.py --check    # only verify the archives already in data/raw

The script tries the official URLs of each archive in turn. If a server is down, download the file by
hand from the page listed in the README, put it in data/raw/<group>/ and run the script again.
Every archive must match its SHA-256 below, which was taken from the files behind the paper's
results. An archive that is already present and correct is not downloaded again.

Leipzig datasets: CC BY 4.0, cite Saeedi et al. (ADBIS 2017) and Koepcke et al. (PVLDB 2010).
Alaska: MIT licence, cite Crescenzi et al. (2021).
"""
import argparse
import hashlib
import os
import subprocess
import sys
import tarfile
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "extracted")

LEIPZIG = "https://dbs.uni-leipzig.de/files/datasets/"
OLD = "https://old.dbs.uni-leipzig.de/"
ALASKA = "https://raw.githubusercontent.com/merialdo/research.alaska/main/"

# group, file, sha256, official URLs
FILES = [
    ("leipzig", "geographicalSettelments.zip",
     "76a5b8d261607f6c77a9cd79eaf4b0bb60e8b4ebfad3802b4bd01a02d97cc02e",
     [LEIPZIG + "geographicalSettelments.zip", OLD + "file/geographicalSettelments.zip"]),
    ("leipzig", "DBLP-ACM.zip",
     "e37e7ed8e06722499e6d9e94583fdec279207b13ce6270a37595b6a5d594bc40",
     [LEIPZIG + "DBLP-ACM.zip", OLD + "file/DBLP-ACM.zip"]),
    ("leipzig", "5Party-ocp20.tar.gz",
     "4cecc0ddba08793befbc448696268bcf8a26e22e7fd7ff20a3cba327d9e1fd6c",
     [LEIPZIG + "saeedi/5Party-ocp20.tar.gz", OLD + "ds/5Party-ocp20.tar.gz"]),
    ("leipzig", "10Party-ocp20.tar.gz",
     "c19967c426488ea3ae4b35f36620b6b26ec0cbed407826cf878cee9b7971d883",
     [LEIPZIG + "saeedi/10Party-ocp20.tar.gz", OLD + "ds/10Party-ocp20.tar.gz"]),
    ("alaska", "camera.tar.gz",
     "2c22d05c7e161d788c4366eff68f9cf40fa59d50317beb7fbb6f2081818c1e44", [ALASKA + "camera.tar.gz"]),
    ("alaska", "monitor.tar.gz",
     "9084b8998d5afa283865dfcf8e1f3cc4137f6befbe431903a4d83df4b3f7b45d", [ALASKA + "monitor.tar.gz"]),
]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd):
    try:
        return subprocess.run(cmd, cwd=ROOT).returncode == 0
    except FileNotFoundError:
        print(f"  {cmd[0]} is not installed")
        return False


def fetch(name, digest, urls, folder):
    path = os.path.join(folder, name)
    if os.path.exists(path) and sha(path) == digest:
        print(f"ok       {name} (already here)")
        return path
    print(f"fetching {name}")
    part = path + ".part"
    for url in urls:
        print(f"  trying {url}")
        got = run(["curl", "-fL", "--connect-timeout", "10", "--retry", "1", "-sS", "-o", part, url])
        if got and sha(part) == digest:
            os.replace(part, path)
            print("  verified")
            return path
        if got:
            print("  the checksum differs from the file the paper used, so it is not kept")
        if os.path.exists(part):
            os.remove(part)
    return None


def unpack(path, dest):
    """Unpack into dest, refusing any member that would land outside it."""
    os.makedirs(dest, exist_ok=True)
    base = os.path.realpath(dest) + os.sep
    is_zip = path.endswith(".zip")
    with (zipfile.ZipFile(path) if is_zip else tarfile.open(path)) as a:
        for m in (a.infolist() if is_zip else a.getmembers()):
            name = m.filename if is_zip else m.name
            if not (os.path.realpath(os.path.join(dest, name)) + os.sep).startswith(base):
                sys.exit(f"unsafe path in {path}: {name}")
            if not is_zip and not (m.isfile() or m.isdir()):
                sys.exit(f"unexpected link or device in {path}: {name}")
        a.extractall(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only verify archives already in data/raw")
    args = ap.parse_args()
    failed = []
    for group, name, digest, urls in FILES:
        folder = os.path.join(RAW, group)
        path = os.path.join(folder, name)
        if args.check:
            good = os.path.exists(path) and sha(path) == digest
            print(("ok       " if good else "BAD      ") + name)
            if not good:
                failed.append(name)
            continue
        os.makedirs(folder, exist_ok=True)
        path = fetch(name, digest, urls, folder)
        if path is None:
            failed.append(name)
            continue
        dest = os.path.join(OUT, group, name.replace(".tar.gz", "").replace(".zip", ""))
        marker = os.path.join(dest, ".unpacked")
        if not os.path.exists(marker):
            unpack(path, dest)
            open(marker, "w").close()
    if failed:
        sys.exit("FAILED: " + ", ".join(failed))
    print("All done.")


if __name__ == "__main__":
    main()
