"""Link a local read-only inspection driver with pristine pinned SimC objects."""

import hashlib
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / "out/v2/sampling"
BASE = ROOT / "build/rotation-repro"
ENGINE = BASE / "source/engine"
LIB = BASE / "objects/engine/libengine.a"
ARCHIVE = BASE / "simc.tgz"
REV = "852a46667bbc4603f6206cc5b7653189cd84f039"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build():
    WORK.mkdir(exist_ok=True, parents=True)
    if sha(ARCHIVE) != "877d0fc95303573f500dc8512cc51dd16eb590fb712b8710d0c88c0728aecd36":
        raise RuntimeError("need the pinned 852a466 source archive")
    # The local reproducible build overlays two translation units. Replace both
    # by archive originals at link time, leaving the shared build untouched.
    flags = [
        "c++",
        "-O2",
        "-DNDEBUG",
        "-std=c++20",
        "-DSC_NO_NETWORKING",
        "-I" + str(ENGINE),
        "-I" + str(ENGINE / "include"),
        "-I" + str(ENGINE / "lib"),
    ]
    objects = []
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for entry in archive:
            rel = entry.name.removeprefix(f"simc-{REV}/engine/")
            if (
                rel == entry.name
                or not entry.isfile()
                or not rel.endswith((".cpp", ".hpp", ".hh", ".inc", ".h"))
            ):
                continue
            path = ENGINE / rel
            data = archive.extractfile(entry).read()
            if path.read_bytes() == data:
                continue
            if rel not in ("sim/sim.cpp", "class_modules/sc_rogue.cpp"):
                raise RuntimeError(f"unexpected source change {rel}")
            src = WORK / path.name
            obj = src.with_suffix(".o")
            objects.append(obj)
            if (
                not obj.exists()
                or not src.exists()
                or src.read_bytes() != data
                or obj.stat().st_mtime < LIB.stat().st_mtime
            ):
                src.write_bytes(data)
                subprocess.run([*flags, "-I" + str(path.parent), "-c", src, "-o", obj], check=True)
    subprocess.run([*flags, HERE / "probe.cpp", *objects, LIB, "-o", WORK / "inspect"], check=True)


if __name__ == "__main__":
    build()
