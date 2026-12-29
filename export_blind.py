"""Export aggregate scores for the exact locked release. No raw traces or cloud state."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def export(campaign):
    run = campaign / "archive/run"
    state = read(run / "state.json")
    require(state["phase"] in ("complete", "partial") and
            state["test_done"] == state["test_target"] == 648,
            "Wait for a closed campaign with all 648 primary evaluations.")
    index = read(ROOT / "index.json")
    proof = read(campaign / "verified.json")
    require(proof["valid"] and not proof["dry"] and proof["model_count"] == 27 and
            proof["verification"]["test"]["cells"] == 648 and
            proof["protocol"] == state["protocol"] == index["protocol"] and
            state["test_lock"] == sha(run / "test.lock.json") == index["selection_sha256"],
            "Campaign or verification mismatch.")
    path = run / "results.json"
    require(sha(path) == state["artifacts"]["results"], "Results checksum mismatch.")
    results = read(path)
    require(results["full"] and not results["dry"] and
            results["protocol"] == index["protocol"] and
            set(results["specs"]) == set(index["models"]), "Wrong results panel.")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["spec", "metric", "case", "kind", "initial_targets", "waves",
                     "seconds", "takeover_s", "pairs", "native_dps", "relay_dps",
                     "gain_pct", "formal", "passed"])
    for name, entry in sorted(index["models"].items()):
        row = results["specs"][name]
        actor = "actors/" + name + ".relay"
        require(row["model"]["sha"] == entry["files"][actor] == sha(ROOT / actor)
                and row["metric"] == entry["metric"], "Model mismatch: " + name)
        cases = row["test"]
        require(len(cases) == 24 and len({q["cid"] for q in cases}) == 24, name)
        for q in cases:
            scene = q["scene"]
            ref, model = float(q["dps"]["native"]), float(q["dps"]["v2"])
            require(ref > 0 and model >= 0 and math.isfinite(ref + model) and
                    abs(model / ref - 1 - float(q["gain"])) < 1e-9 and
                    re.fullmatch(r"test_[0-9]{3}", q["cid"]) and
                    q["kind"] in ("talent", "gear", "joint", "low") and
                    isinstance(q["formal"], bool) and
                    (isinstance(q["passed"], bool) if q["formal"] else q["passed"] is None),
                    "Unexpected test record")
            writer.writerow([name, entry["metric"], q["cid"], q["kind"], int(scene["n"]),
                             len(scene["waves"]), int(scene["seconds"]), float(scene["takeover"]),
                             int(q["pairs"]), ref, model, round(100 * q["gain"], 7),
                             int(q["formal"]), int(q["passed"]) if q["formal"] else ""])
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = export(args.campaign)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="") as dest:
            dest.write(text)
    else:
        sys.stdout.write(text)
