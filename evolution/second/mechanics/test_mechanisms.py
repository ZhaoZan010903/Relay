"""Run with python -B -m unittest evolution.second.mechanics.test_mechanisms."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..bridge.engine import MECHANISM, dtype
from ..bridge.mechanism_build import PINNED, instrument, mechanism_objects
from .checks import inspect_trace
from .schema import MARKS, SPECIAL_DOTS, describe
from .summary import ENH, FROST, INDEX, NAMES, ROGUE, UNHOLY, summarize
from .windows import pack_frames, reduce_frames

HERE = Path(__file__).resolve().parent
BRIDGE = HERE.parent / "bridge"
ROOT = HERE.parents[2]


class Contract(unittest.TestCase):
    def test_km_response_stops_at_combat_boundary(self):
        steps = np.zeros(5, dtype=dtype(2))
        steps["id"] = 1
        m = steps["m"]
        m[[0, 1, 3], 106] = m[[0, 1, 3], 110] = 1
        m[1, 89] = 0.3
        m[3, 103] = 0.85
        m[2, 111] = m[4, 111] = 1
        bits = pack_frames(FROST, steps, [])
        result = reduce_frames(FROST, bits, [2, 3])
        self.assertEqual(result["km_lt2"]["n"], 0)
        self.assertEqual(result["km_ge2"]["n"], 2)
        self.assertEqual(result["km_ge2"]["spent"], 1)
        self.assertEqual(result["km_high"]["spent"], 1)
        with self.assertRaises(ValueError):
            reduce_frames(FROST, bits, [2, 2])

    def test_current_target_and_secondary_bleed_refresh(self):
        steps = np.zeros(4, dtype=dtype(2))
        steps["id"] = 1
        steps["a"] = [0, 1, 1, 2]
        steps["current"] = 0
        steps["cast"] = [0, 2, 2, 2]
        steps["m"][1, 106] = 1
        steps["m"][1, 28] = 1
        flags = pack_frames(ROGUE, steps, ["garrote", "rupture", "target_3"])
        results = reduce_frames(ROGUE, flags, [4])
        self.assertEqual(
            results["rupture_secondary"], dict(n=2, new=1, refresh=1, before=0)
        )
        self.assertEqual(results["garrote_main"]["new"], 1)
        self.assertEqual(sum(r["n"] for r in results.values()), 3)

    def test_ready_reset_separates_spend_and_overflow(self):
        steps = np.zeros(5, dtype=dtype(2))
        steps["id"] = 1
        m = steps["m"]
        m[:, 112] = 1
        m[0, 108] = 1
        m[1, 88] = 1
        m[2:4, 92] = 1
        m[2, 93] = 1
        m[3, 98] = m[3, 122] = m[3, 123] = 1
        result = reduce_frames(ENH, pack_frames(ENH, steps, []), [3, 2])
        self.assertEqual(result["reset_full"]["n"], 1)
        self.assertEqual(result["reset_full"]["spent"], 1)
        self.assertEqual(result["reset_full"]["overflow"], 1)
        self.assertEqual(result["reset_room"]["n"], 1)
        self.assertEqual(result["tempest"]["n"], 0)

    def test_wire_layout(self):
        text = (BRIDGE / "mechanism.hpp").read_text()
        counters = re.search(r"enum Counter : unsigned \{(.*?)\};", text, re.DOTALL)[1]
        self.assertEqual(
            tuple(t.strip() for t in counters.split(",")), (*NAMES, "count")
        )
        self.assertEqual(MECHANISM.itemsize, 4 + len(NAMES) * 8)
        self.assertEqual(dtype(256)["m"].shape, (128,))
        self.assertEqual(dtype(256)["m"].base, np.dtype("<f4"))

    def test_fields(self):
        for key in (
            set(MARKS) | set(SPECIAL_DOTS) | {ROGUE, FROST, UNHOLY, ENH, "warrior_fury"}
        ):
            fields = describe(key, {})
            self.assertEqual(len(fields), 128)
            self.assertTrue(all(f["scale"] > 0 for f in fields))
            self.assertEqual(fields[70]["name"], "target_8_current")
            self.assertEqual(fields[73], {"name": "target_8_age_s", "scale": 60})
            if key in (ROGUE, FROST, ENH):
                self.assertFalse(any(f["name"].startswith("reserved_") for f in fields))
        self.assertEqual(describe(ROGUE, {})[4]["name"], "target_1_deadly_poison_dot_s")
        self.assertEqual(
            describe(ROGUE, {})[5]["name"], "target_1_amplifying_poison_fraction"
        )
        self.assertEqual(describe(FROST, {})[93]["name"], "rune_time_to_6_s")
        self.assertEqual(describe(ENH, {})[93]["name"], "delta_mw_overflow")
        self.assertEqual(
            describe("druid_balance", {})[104]["name"], "moonfire_coverage"
        )
        with self.assertRaises(ValueError):
            describe("bad_spec", {"dots": ["x"] * 9})

    def test_source_guards(self):
        for name in PINNED:
            with self.assertRaises(ValueError):
                instrument(b"wrong build", name)
        self.assertEqual(len(mechanism_objects(Path("."))), 4)
        self.assertEqual(mechanism_objects(Path("."), True), [Path("mechanism-sub.o")])
        # C++ monitors must not consult teacher state, future spawns, or rolls.
        for file in [
            *BRIDGE.glob("mechanism_*.inc"),
            BRIDGE / "mechanism_state.hpp",
            BRIDGE / "mechanism.cpp",
        ]:
            with self.subTest(file=file.name):
                text = file.read_text()
                for banned in (
                    "max_time",
                    "raid_events",
                    "time_to_die",
                    "rng()",
                    "get_target_data(",
                    "get_dot(",
                    "create_expression(",
                    "action_priority_list",
                    "fight_remains",
                ):
                    self.assertNotIn(banned, text)

    @unittest.skipUnless(
        (ROOT / "build/relay-simc-src").exists(), "SimC source checkout optional"
    )
    def test_staged_copies(self):
        for name in PINNED:
            path = ROOT / f"build/relay-simc-src/engine/class_modules/sc_{name}.cpp"
            original = path.read_bytes()
            content = instrument(original, name)
            self.assertTrue(content.endswith(f'#include "mechanism_{name}.inc"\n'))
            self.assertIn("::v2::mechanics::", content)
            self.assertEqual(original, path.read_bytes())

    def test_summary_rates(self):
        rows = np.zeros(2, dtype=MECHANISM)
        a = rows["counters"]
        a[:, INDEX["mw_gained"]] = [99, 1]
        a[:, INDEX["mw_overflow"]] = [20, 5]
        v = summarize(rows, ENH)
        self.assertEqual(v["rates"]["mw_overflow_share"], 0.2)
        self.assertIsNone(v["rates"]["hot_hand_share"])
        self.assertEqual(v["per_fight"]["mw_gained"], 50.0)
        self.assertNotIn("km_procs", v["totals"])
        json.dumps(v, allow_nan=False)
        a[:, INDEX["lethal"]] = 1
        a[:, INDEX["lethal_second"]] = 2
        a[:, INDEX["deadly_hits"]] = 3
        a[0, INDEX["amplifying_hits"]] = 2
        a[0, INDEX["last_amplifying_at"]] = 17.5
        v = summarize(a, ROGUE)
        self.assertEqual(v["both_triggered_fights"], 1)
        self.assertEqual(v["loadouts"][0]["lethal_second"], "amplifying")
        self.assertEqual(v["per_fight"]["last_amplifying_at"], 17.5)
        with self.assertRaises(ValueError):
            summarize(a[:, :-1], ENH)
        a[0, 0] = np.inf
        with self.assertRaises(ValueError):
            summarize(a, FROST)

    def test_trace_rejects_unobserved_or_leaking_target(self):
        steps = np.zeros(2, dtype=dtype(3))
        steps["id"] = 1
        steps["x"][:, 0] = [0, 3]
        steps["entity"] = -1
        steps["entity"][:, 0] = 0
        steps["m"][:, 0] = 1
        steps["m"][:, 80] = 1 / 8
        steps["m"][1, 3] = 3 / 60
        mechanism = np.zeros(1, dtype=MECHANISM)
        mechanism["counters"][0, :2] = [2, 2]
        result = SimpleNamespace(steps=steps, mechanism=mechanism)
        schema = {"actions": ["wait"], "features": ["elapsed", "x", "y"]}
        self.assertEqual(inspect_trace(result, schema, "generic")[0]["free"], 2)
        for slot, value in ((12, 1), (3, 0), (1, 0.95), (2, 1.01)):
            with self.subTest(slot=slot):
                saved = steps["m"][1, slot]
                steps["m"][1, slot] = value
                with self.assertRaises(ValueError):
                    inspect_trace(result, schema, "generic")
                steps["m"][1, slot] = saved


if __name__ == "__main__":
    unittest.main()
