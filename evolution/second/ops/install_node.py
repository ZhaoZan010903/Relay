"""Bootstrap payload executed by Colab. Receives an allowlisted manifest, never credentials."""

import ctypes, ctypes.util, hashlib, io, json, os, subprocess, sys, tarfile
from pathlib import Path


def require(value, label):
    if not value:
        raise ValueError(label)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unpack(root, parent, tag, archive):
    encoded = []
    for part in archive["parts"]:
        data = (parent / (tag + "-" + part["name"])).read_bytes()
        require(sha(data) == part["sha"] and len(data) == part["bytes"], "partial upload")
        encoded.append(data)
    lib = ctypes.CDLL(ctypes.util.find_library("zstd") or "libzstd.so.1")
    raw_size = archive["raw"]
    require(0 < raw_size < 1_200_000_000, "archive size")
    dec = lib.ZSTD_decompress
    dec.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    dec.restype = ctypes.c_size_t
    dest = ctypes.create_string_buffer(raw_size)
    src = b"".join(encoded)
    require(
        dec(dest, raw_size, src, len(src)) == raw_size and sha(dest) == archive["sha"],
        "zstd digest mismatch",
    )
    with tarfile.open(fileobj=io.BytesIO(dest.raw), mode="r:") as tar:
        for member in tar:
            name = Path(member.name)
            require(member.isfile() and not name.is_absolute() and ".." not in name.parts, "unsafe path")
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            raw = tar.extractfile(member).read()
            require(len(raw) == member.size, "truncated input")
            if target.exists():
                require(sha(target.read_bytes()) == sha(raw), "unexpected prior file")
            else:
                temp = target.with_name("." + name.name + ".partial")
                temp.write_bytes(raw)
                temp.chmod(0o700 if member.name.startswith("engines/simc-") else 0o600)
                temp.replace(target)


def install(parent, tag, delivery, *, pilot_only=False, device="cuda", relaunch=False):
    os.umask(0o077)
    parent = Path(parent).resolve()
    root = parent / tag
    root.mkdir(mode=0o700, exist_ok=True)
    claimed = root / ".claimed"
    if claimed.exists():
        require(claimed.read_text() == delivery["protocol"], "different campaign")
        if not relaunch:
            return dict(installed=True, duplicate=True)
        if (root / "node.json").is_file():
            state = json.loads((root / "node.json").read_bytes())
            pid = state["pid"]
            cmd = Path("/proc") / str(pid) / "cmdline"
            require(
                not (cmd.exists() and b"evolution.second.ops.node" in cmd.read_bytes()),
                "process still live",
            )
            require(state["phase"] != "complete", "closed")
    else:
        for archive in delivery["archives"]:
            unpack(root, parent, tag, archive)
        for name, expected in delivery["files"].items():
            require(sha((root / name).read_bytes()) == expected, "source digest")
        require(
            sha((root / "panel/protocol.json").read_bytes()) == delivery["protocol"], "protocol digest"
        )
        require(sha((root / "pilot/protocol.json").read_bytes()) == delivery["pilot"], "smoke digest")
        with claimed.open("x") as f:
            f.write(delivery["protocol"])
    env = dict(
        PATH=os.environ.get("PATH", os.defpath),
        HOME=str(root),
        LANG="C.UTF-8",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    for k in ("LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        if k in os.environ:
            env[k] = os.environ[k]
    cmd = [
        sys.executable,
        "-Bu",
        "-m",
        "evolution.second.ops.node",
        "--protocol",
        delivery["protocol"],
        "--device",
        device,
        "--seconds",
        str(json.loads((root / "panel/protocol.json").read_bytes()).get("budget_s", 7200)),
    ]
    if pilot_only:
        cmd += ["--pilot-only"]
    with (root / "node.log").open("ab") as log:
        subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=root,
            start_new_session=True,
        )
    return dict(installed=True, duplicate=False)
