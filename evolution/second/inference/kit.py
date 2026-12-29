"""Build a deterministic, C++20-only actor kit from a closed and audited campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from ..design import check, digest, read, save
from ..mechanics.schema import describe as describe_mechanisms
from ..simulate import locate
from .check import REFERENCE, ROOT, SRC, load_bundle, pack_input, samples


def archive(out, entries, prefix):
    out.parent.mkdir(parents=True, exist_ok=True)
    check(
        re.fullmatch(r"[a-zA-Z0-9_.-]+", prefix) and prefix not in (".", ".."), "prefix"
    )
    tmp = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(
        tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5
    ) as z:
        for name, data in sorted(entries.items()):
            check(
                name
                and not Path(name).is_absolute()
                and ".." not in name.split("/")
                and "\\" not in name,
                "path",
            )
            info = zipfile.ZipInfo(prefix + "/" + name)
            info.create_system = 3
            if isinstance(data, Path):
                check(data.is_file() and not data.is_symlink(), "expected regular file")
                info.external_attr = (
                    0o100755 if data.stat().st_mode & 0o111 else 0o100644
                ) << 16
                with data.open("rb") as src:
                    info.compress_type = zipfile.ZIP_DEFLATED
                    with z.open(info, "w") as dst:
                        shutil.copyfileobj(src, dst, length=1048576)
            else:
                info.external_attr = 0o100644 << 16
                z.writestr(
                    info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=5
                )
    with zipfile.ZipFile(tmp, "r") as z:
        check(z.testzip() is None and len(z.infolist()) == len(entries), "zip integrity")
    os.replace(tmp, out)


def as_json(x):
    return (
        json.dumps(x, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode()


def actor_kit(root, dest, *, tracepack=False):
    from ..review.mechanisms import policy_details
    panel, run, state = locate(root)
    plan = read(panel / "protocol.json")
    verify = read(root / "verified.json")
    check(
        verify["protocol"] == state["protocol"]
        and verify["valid"]
        and verify["dry"] == plan["dry"],
        "post-freeze audit",
    )
    spec_list = sorted(plan["specs"])
    results = read(run / "results.json")["specs"]
    models = read(run / "test.lock.json")["models"]
    manifest = read(panel / "train/manifest.json")["specs"]
    check(
        digest(panel / "static.json") == plan["static_hash"]
        and set(spec_list) == set(models) == set(results),
        "spec inventory",
    )
    index = {key: plan[key] for key in ("game", "commit", "dry")}
    index.update(protocol=state["protocol"], version=3, frame="RLYFRM03", models={})
    entries = {
        name: (SRC / name).read_bytes()
        for name in ("CMakeLists.txt", "demo.cpp", "README.md")
    }
    for p in (REFERENCE, SRC / "policy.hpp", SRC.parent / "learner/policy.hpp"):
        entries[str(p.relative_to(ROOT))] = p.read_bytes()
    license_file = (ROOT / "LICENSE")
    check(license_file.exists(), "GPLv3 text missing")
    entries["COPYING"] = license_file.read_bytes()
    table = (
        (SRC.parent / "bridge/README.md")
        .read_text()
        .split("| z 下标", 1)[1]
        .split("\n\n")[0]
    )
    entries["mechanics.md"] = ("# 战斗机制输入\n\n| z 下标" + table + "\n").encode()
    entries["mechanics-m.md"] = (SRC.parent / "mechanics/README.md").read_bytes()
    entries["static.json"] = (panel / "static.json").read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        for key in spec_list:
            check(re.fullmatch(r"[a-z][a-z0-9_]+", key), "spec name")
            schema = panel / "bases" / key / "schema.json"
            spec = read(schema)
            m = len(spec["actions"])
            tag = spec["schema_id"]
            check(tag == plan["specs"][key]["version"], "schema")
            actor = run / "actors" / (key + ".relay")
            proof = results[key]["model"]
            check(digest(actor) == proof["sha"], "actor digest")
            parts = {part: models[key][part] for part in ("v1.rly", "v2.head")}
            n = load_bundle(
                actor,
                Path(tmp),
                protocol=state["protocol"],
                key=key,
                base_digest=parts["v1.rly"],
                head_digest=parts["v2.head"],
                tag=tag,
            )
            raw = (Path(tmp) / "v2.head").read_bytes()
            head = struct.unpack_from("<6I", raw, 8)
            policy_info = policy_details(Path(tmp) / "v2.head", spec["actions"])
            retained = models[key].get("previous.head") == parts["v2.head"]
            origin = state["specs"][key]["dev"]
            check(
                head[:4] == (len(spec["features"]), m, plan["features"], tag),
                "feature layout",
            )
            records = samples(
                run / "replay" / key / "diverse.npz",
                key,
                state["specs"][key],
                manifest[key],
                n,
                8,
            )

            def example_quality(row):
                samples = row[1][:8]
                options = (
                    samples["target_mask"]
                    if "target_mask" in samples.dtype.names
                    else None
                )
                multi = (
                    (options & (options - 1) != 0).any(1).sum()
                    if options is not None
                    else 0
                )
                return multi, len(samples)

            config, trace, _, _, _ = max(records, key=example_quality)
            frame = pack_input(
                [(config, trace[:8], None, None, None)], n, m, plan["features"], tag
            )
            labels = spec["actions"]
            check(all(s and len(s.splitlines()) == 1 for s in labels), "action text")
            files = {
                "actors/" + key + ".relay": actor.read_bytes(),
                "examples/" + key + ".frame": frame,
                "schema/" + key + ".txt": ("\n".join(labels) + "\n").encode(),
                "schema/" + key + ".json": schema.read_bytes(),
                "schema/" + key + ".m.json": as_json(describe_mechanisms(key, spec)),
            }
            entries.update(files)
            index["models"][key] = {
                "parts": parts,
                "schema_id": tag,
                "features": n,
                "actions": m,
                "weights": proof["weights"],
                "head_format": raw[:8].decode("ascii"),
                "target_enabled": bool(head[4] & 16),
                "direct_skills": policy_info["direct_skills"],
                "source": "previous" if retained else origin["chosen"],
                "unchanged_from_parent": retained,
                "parent_head": models[key].get("previous.head"),
                "proposal_head": models[key].get("proposal.head"),
                "initial_preferred_on_dev": bool(origin["fallback"]),
                "metric": plan["specs"][key]["metric"],
                "files": {p: hashlib.sha256(b).hexdigest() for p, b in files.items()},
            }
    entries["index.json"] = as_json(index)
    entries["SHA256SUMS"] = (
        "".join(
            f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in sorted(entries.items())
        )
    ).encode()
    name = "Relay-Gen3-Models" + ("-QA" if plan["dry"] else "")
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / (name + ".zip")
    archive(path, entries, name)
    log = []
    diagnostic = None
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp) / name
        with zipfile.ZipFile(path, "r") as z:
            z.extractall(tmp)
        for args in [
            ["sha256sum", "--check", "--quiet", "SHA256SUMS"],
            [
                "cmake",
                *(["-G", "Ninja"] if shutil.which("ninja") else []),
                "-S",
                ".",
                "-B",
                "build",
                "-DCMAKE_BUILD_TYPE=Release",
            ],
            ["cmake", "--build", "build", "--config", "Release", "-j", "2"],
            [
                "ctest",
                "--test-dir",
                "build",
                "-C",
                "Release",
                "--output-on-failure",
                "--output-junit",
                str((stage / "tests.xml").resolve()),
            ],
        ]:
            job = subprocess.run(
                args,
                cwd=stage,
                check=False,
                stderr=subprocess.STDOUT,
                stdout=subprocess.PIPE,
                timeout=240,
                text=True,
            )
            if job.returncode:
                raise RuntimeError(job.stdout[-4000:])
            log.append(job.stdout)
        tests = ElementTree.parse(stage / "tests.xml").findall("testcase")
        check(
            sorted(t.attrib["name"] for t in tests) == spec_list
            and all(
                t.attrib.get("status") == "run" and len(t.findall("failure")) == 0
                for t in tests
            )
            and "100% tests passed" in log[-1],
            "missing CTests",
        )
        if tracepack:
            from .trace import validate_tracepack

            diagnostic = validate_tracepack(root, stage, root / "review")
    result = dict(
        protocol=state["protocol"],
        dry=plan["dry"],
        models=len(spec_list),
        file=path.name,
        sha256=digest(path),
        bytes=path.stat().st_size,
        compiled=True,
        ctest=spec_list,
        local_fights=diagnostic,
        sha256sum=True,
    )
    save(dest / "cpp20.json", result)
    print(
        path,
        len(spec_list),
        "models verified and replayed",
        result["bytes"],
        "bytes",
        result["sha256"],
    )
    return result


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("root", type=Path)
    arg.add_argument("--out", type=Path)
    a = arg.parse_args()
    actor_kit(a.root, a.out or a.root / "release")
