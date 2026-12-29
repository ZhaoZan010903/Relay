"""Round trips read train only. Fixtures and outputs live in a disposable directory."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from .build_probe import WORK
if not (WORK / "pack/train/manifest.json").is_file():
    raise unittest.SkipTest("Needs external SimC database and training profile fixtures")
from .encode_profile import PACK, convert, local, read, sanitize, sha


class EncodeProfileTest(unittest.TestCase):
    def test_roundtrip(self):
        train = read(PACK / "train/manifest.json")["specs"]
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            for k, i in [("mage_fire", 16), ("rogue_subtlety", 0), ("evoker_augmentation", 33)]:
                with self.subTest(k=k):
                    row = train[k][i]
                    raw = (PACK / "train" / row["profile"]).read_text()
                    src = Path(tmp) / (k + ".simc")
                    if k == "rogue_subtlety":
                        raw = "\n".join(l for l in raw.splitlines() if not l.startswith("actions"))
                    src.write_text(raw)
                    dst = convert(src, Path(tmp) / k, fixed_team=k == "evoker_augmentation")
                    meta = read(dst / "metadata.json")
                    self.assertEqual(
                        (dst / "static.f32").read_bytes(),
                        np.asarray(row["static"], dtype="<f4").tobytes(),
                    )
                    for field in ("gear_sha256", "talent_sha256", "hero_id", "ilvl"):
                        self.assertEqual(meta[field], row[field])
                    self.assertEqual(meta["source_sha256"], sha(src))
                    self.assertEqual(meta["profile_sha256"], sha(dst / "actor.simc"))
                    self.assertEqual(meta["players"], len(meta["allies"]) + 1)
                    self.assertEqual(
                        sanitize((dst / "actor.simc").read_text(), bool(meta["allies"]))[-1],
                        (dst / "actor.simc").read_text(),
                    )
                    for name, digest in meta["allies"].items():
                        self.assertEqual(sha(dst / name), digest)

    def test_reject(self):
        base = (PACK / "train/mage_fire/train_000.simc").read_text()
        for bad in (
            "../bad.simc",
            "input=evil.simc",
            "mage=x",
            "iterations=2",
            "profile=../../xxx",
            "html=x",
            "wowhead=1",
            "flask=abc input=file",
            "actions+=/wait",
            "$(var)=blah",
            "item_db_source=wowhead",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sanitize(base + "\n" + bad, False)
        for bad in (
            base.replace("spec=fire", "spec=holy"),
            base.replace("role=spell", "role=heal"),
            base.replace("level=90", "level=89"),
            base.replace("talents=", "talents=../", 1),
            base.replace(",id=", ",id=999999999,bonus_id=", 1),
        ):
            with self.assertRaises(ValueError):
                sanitize(bad, False)
        with self.assertRaises(ValueError):
            sanitize((PACK / "train/evoker_augmentation/train_000.simc").read_text(), False)
        with self.assertRaises(ValueError):
            local("/tmp/any.simc")
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            ref = Path(tmp) / "ref.simc"
            ref.symlink_to("/tmp/external.simc")
            with self.assertRaises(ValueError):
                local(ref)
        with self.assertRaises(ValueError):
            convert(PACK / "train/mage_fire/train_000.simc", PACK / "forbidden")
