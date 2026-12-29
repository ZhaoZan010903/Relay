"""Independent post-run audit of controls, paired outcomes and training provenance.

This module never calls the optimizer. It will not open an active test matrix.
"""

from __future__ import annotations

import argparse, math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import t, nct
from .design import read, digest, identity, check, save, files_at, Scene, RANGES, third, protocol_valid
from .runtime import validate_log

SPEC_GATE = {
    "min_gain": 0.005,
    "alpha": 0.05,
    "batches": 3,
    "power": 0.90,
    "minimum_per_batch": 200,
    "dev_sd_multiplier": 1.10,
}
PREFIX = ("takeover_time", "prefix_damage", "prefix_calls", "prefix_potion_used")


def near(x, y, label="value"):
    check(math.isclose(float(x), float(y), abs_tol=1e-10, rel_tol=1e-9), label + " mismatch")


def chronology(out, s):
    """No optimizer operation is allowed once development has been sealed."""
    history = [read(out / "log" / f"{i:06d}.json") for i in range(s["serial"])]
    pre = [r["phase"] for r in history if r["action"] == "phase"]
    expected = ["generalize", "select", "evolve", "freeze_dev", "dev", "freeze_test", "test"]
    check(pre[: len(expected)] == expected, "unexpected stage order")
    check(all(a["elapsed"] <= b["elapsed"] for a, b in zip(history, history[1:])), "time order")
    for split in ("dev", "test", "extra"):
        if split + "_lock" not in s:
            continue
        lock = read(out / (split + ".lock.json"))
        check(lock["protocol"] == s["protocol"] and lock["source"] == s["source"], "cross-run matrix")
        stamp = history[lock["ordinal"]]
        check(stamp["phase"] == split and stamp["previous"] == lock["previous"], "uncommitted lock")
        if split == "dev":
            check(
                all(
                    v["action"] in ("phase", "matrix", "resume", "recovery")
                    for v in history[lock["ordinal"] :]
                ),
                "optimization after freeze",
            )
            check(
                len({v["next_seed"] for v in history[lock["ordinal"] :]}) == 1,
                "training seed allocator changed",
            )
        for k, parts in lock["models"].items():
            for name, sha in parts.items():
                check(digest(out / "models" / k / name) == sha, "frozen weight mismatch")
    return history


def inspect_fit(fit):
    check(
        fit["shared"] == fit["student"] == False
        and fit["distill_steps"] == fit["counterfactuals"] == 0
        and fit["protocol"] == "specialist_bc_dagger_paired_ppo",
        "unexpected training method",
    )
    for stat in fit["specs"].values():
        check(0 <= stat["trace_error"] < 0.05, "off policy")


def train_audit(out, s, protocol, history):
    low, high = RANGES["smoke" if protocol["dry"] else "train"]
    train = {
        k: {item["scene"]["cid"]: item for item in rows}
        for k, rows in protocol["scenarios"]["train"].items()
    }
    cohorts = defaultdict(dict)
    for stage in ("s1", "bc"):
        table = {}
        for file in sorted((out / "training").glob(stage + "-fit-*.json")):
            block = read(file)
            inspect_fit(block)
            table[file.stem.split("-")[-1]] = digest(file)
            for k, item in block["specs"].items():
                check(stage not in cohorts[k], "repeated fit stage")
                cohorts[k][stage] = item
        check(identity(table) == s["artifacts"][stage + "-fit"], "fit receipts")
    hashes = {(r["key"], r["number"]): r for r in history if r["action"] == "evolve"}
    result = {}
    for k, st in s["specs"].items():
        check(len(cohorts[k]) == 2, "missing BC phase")
        check(st["generation"] > 0 and len(st["history"]) == st["generation"] + 1, "missing generation")
        for name, sha in st["evidence"].items():
            check(digest(out / "replay" / k / (name + ".npz")) == sha, "replay digest")
        ref = st["s1"]["reference"]
        games = 0
        for i, item in enumerate(ref):
            check(
                digest(out / "s1" / k / f"{i}.npz") == item["sha"] and item["scene"]["lust"] == -1,
                "S1 receipt",
            )
            check(low <= item["seed"] < high, "S1 seed")
            games += item["count"] * (2 if item["aligned"] else 3)
        check(digest(out / "training" / ("scout-" + k + ".npz")) == st["scout_sha"], "scout proof")
        rows = read(out / "training" / ("contexts-" + k + ".json"))
        bank = st["scout"]
        check(set(r["cid"] for r in rows) == set(bank) <= train[k].keys(), "foreign train profile")
        if not protocol["dry"]:
            check(set(bank) == set(train[k]), "incomplete training panel")
        check(all(low <= r["seed"] < high for r in [*rows, *bank.values()]), "train panel seed band")
        games += 2 * sum(r["n"] for r in bank.values()) + 2 * sum(r["count"] for r in rows)
        gauge = sum(bank[c]["n"] for c in st["gauge"])
        games += gauge * (4 if "lineage" in protocol else 3)
        steps = episodes = promoted = 0
        active = []
        proof = st["history"][0]
        for i in range(1, st["generation"] + 1):
            stem = out / "generations" / k / f"{i:04d}"
            ledger = hashes[k, i]
            check(digest(stem.with_suffix(".json")) == ledger["proof"], "generation proof")
            g = read(stem.with_suffix(".json"))
            check(digest(stem.with_suffix(".npz")) == g["scores"], "generation outcomes")
            check(
                g["previous"] == proof["actor"] and g["accepted"] == ledger["promoted"],
                "incumbent changed",
            )
            inspect_fit(g["fit"])
            if third(protocol):
                check(g["fit"]["joint_targets"] and
                      g["learning_parent"] in st["files"] and
                      g["rollout_sha"] == st["files"][g["learning_parent"]] and
                      g["learning_result"] == f"learn-{i:04d}.head" and
                      g["learner_sha"] == st["files"][g["learning_result"]] and
                      g["train_cpu"] > proof.get("train_cpu", 0), "wrong learner trajectory owner")
                if g["learning_parent"].startswith("learn-"):
                    check(g["learning_parent"] == f"learn-{i-1:04d}.head",
                          "nonconsecutive optimizer parent")
                else:
                    check(g["learning_parent"] in ("bc.head", g["previous"]), "foreign optimizer parent")
            settings = g["settings"]
            total = g["fit"]["episodes"]
            check(total == settings["rolls"] * len(g["seen"]), "PPO count")
            check(g["fit"]["policy_steps"] > 0, "PPO did not run")
            games += total * 2
            games += (2 + len(g["candidates"])) * len(g["screen"]) * settings["n"]
            games += 3 * len(g["second"]) * settings["confirm_n"]
            if g["gauge"] is not None:
                games += gauge
            for a in (*g["seen"], *g["screen"], *g["second"]):
                check(
                    a["scene"]["cid"] in bank and a["scene"]["spec"] == k and low <= a["seed"] < high,
                    "training episode origin",
                )
            if g["accepted"]:
                check(
                    g["retained"] > proof["retained"]
                    and g["confirm"]
                    and g["confirm"]["effect"] > 0
                    and not g["confirm"]["regressions"]
                    and ledger["leader"] == g["candidates"][g["winner"]]["sha"],
                    "invalid promotion",
                )
                promoted += 1
            else:
                check(g["actor"] == g["previous"], "unconfirmed change")
            check(ledger["leader"] == st["files"][g["actor"]], "historical best missing")
            steps += g["fit"]["policy_steps"]
            episodes += total
            active.extend(a["scene"]["cid"] for a in g["seen"])
            proof = g
        check(st["accepted"] == promoted and st["champion"] == proof["actor"], "elite archive")
        check(games == s["counts"][k + "/train"], f"{k} training count {games}")
        result[k] = dict(
            games=games,
            ppo=episodes,
            steps=steps,
            contexts=len(bank),
            active_contexts=len(set(active)),
            promotion=promoted,
            teacher=sum(r["teacher"] for r in rows) + sum(c["steps"] for c in ref),
            dagger=st["labels"],
            s1_equal=sum(r["aligned"] for r in ref),
            s1_total=len(ref),
        )
    return result


def eval_audit(out, s, protocol, report, split):
    if split + "_lock" not in s:
        return {}
    lock = read(out / (split + ".lock.json"))
    gate = lock["criteria"]
    check(gate == SPEC_GATE, "statistics relaxed")
    seeds = []
    band = "smoke" if protocol["dry"] else ("test" if split == "extra" else split)
    lower, upper = RANGES[band]
    evaluated = Counter()
    shots = 0
    observed = 0
    earnings = defaultdict(list)
    choices = defaultdict(lambda: defaultdict(list))
    sd = defaultdict(lambda: defaultdict(list))
    native_sums = Counter()
    table = {
        k: {e["scene"]["cid"]: e for e in rows}
        for k, rows in protocol["scenarios"]["dev" if split == "dev" else "test"].items()
    }
    seen = set()
    entries = lock["entries"]
    check(s[split + "_target"] == len(entries), "scope mismatch")
    for piece in s[split + "_receipts"]:
        path = out / piece["path"]
        check(
            path.resolve().is_relative_to(out.resolve()) and digest(path) == piece["sha"], "raw scores"
        )
        with np.load(path, allow_pickle=False) as z:
            for j in range(piece["begin"], piece["end"]):
                row = entries[j]
                check(j == observed == row["id"], "missing test or repeated ID")
                observed += 1
                k = row["key"]
                ctx = Scene.load(row["scene"])
                short = ctx.cid
                check((k, short) not in seen and k == ctx.spec, "repeated experiment")
                seen.add((k, short))
                scheduled = table[k][short]
                check(
                    ctx == Scene.load(scheduled["scene"])
                    and (row["hero"], row["kind"]) == (scheduled["hero"], scheduled["kind"]),
                    "changed conditions",
                )
                calls = row["calls"]
                check(
                    len(set(calls)) == len(calls) and calls[0] == "native",
                    "missing or duplicate reference",
                )
                B = len(row["seeds"])
                n = row["n"]
                stride = row["stride"]
                check(
                    B == (1 if split == "dev" else 3) and stride == (2 if ctx.takeover else 1),
                    "batch protocol",
                )
                for base in row["seeds"]:
                    last = base + 1 + stride * (n - 1)
                    check(lower <= base <= last < upper, "seed outside reserved range")
                    seeds.append((base, last))
                scores = z[f"{j}_score"]
                check(
                    scores.shape == (B, len(calls), n)
                    and np.isfinite(scores).all()
                    and scores.min() >= 0
                    and scores[:, 0].min() > 0,
                    "unpaired scores",
                )
                metrics = z[f"{j}_metrics"]
                arms = z[f"{j}_arms"]
                if third(protocol):
                    events = z[f"{j}_mechanism"]
                    check(events.shape == (len(metrics), n, 64) and np.isfinite(events).all(),
                          "incomplete event accounting")
                    methods = set(row["arms"])
                    if split == "test":
                        check({"v1", "v2", "native"} <= methods and
                              ("previous" in methods) == ("lineage" in protocol) and
                              ("proposal" in methods) == bool(protocol.get("compare_proposal")) and
                              ("no_history" in methods) == ("no_targets" in methods),
                              "incomplete blind controls")
                        check(methods <= set(protocol["blind_arms"]), "unregistered blind arm")
                check(
                    len(metrics) == B * (len(calls) - int(not ctx.takeover)) == len(arms),
                    "missing runtime metrics",
                )
                expected = {(b, a) for b in range(B) for a in range(int(not ctx.takeover), len(calls))}
                check(set(map(tuple, arms)) == expected, "incorrect metrics pairing")
                for b in range(B):
                    sub = metrics[arms[:, 0] == b]
                    if ctx.takeover:
                        for field in PREFIX:
                            check(np.all(sub[field] == sub[field][0]), "pre-control divergence")
                        shots += n
                    if ctx.potion is False:
                        check(not sub["potion_used"].any(), "potion leakage")
                by_name = {}
                for name, pos in zip(row["arms"], row["index"]):
                    if calls[pos] != name:
                        check(
                            (split == "dev" or (third(protocol) and split == "test"
                            and name in ("previous", "proposal", "no_targets", "no_mechanics", "no_config")
                            and calls[pos] != "no_history"))
                            and lock["models"][k][calls[pos] + ".head"]
                            == lock["models"][k][name + ".head"],
                            "nonidentical reused evaluation",
                        )
                    by_name[name] = scores[:, pos, :]
                evaluated[k] += scores.size
                ref = by_name["native"]
                scale = float(np.mean(ref))
                if split == "dev":
                    for name, p in by_name.items():
                        choices[k][name].append(float(p.mean() / scale - 1))
                        sd[k][name].append(float((p - ref).std(ddof=1) / scale))
                    continue
                pred = by_name["v2"]
                cnt = ref.size
                delta = (pred - ref).flatten()
                gain = float(delta.mean() / scale)
                batches = (pred.mean(1) - ref.mean(1)) / ref.mean(1)
                actual = report["specs"][k][split][len(earnings[k])]
                check(actual["cid"] == short and actual["pairs"] == cnt, "pair counts")
                near(actual["gain"], gain, "paired gain")
                independent_ratio = math.fsum(pred.flatten()) / math.fsum(ref.flatten()) - 1.0
                near(independent_ratio, gain, "independent ratio")
                near(
                    actual["variance"],
                    np.var(pred - ref * (1.0 + independent_ratio), ddof=1) / (cnt * scale**2),
                    "paired variance",
                )
                near(actual["baseline"], scale)
                for u, v in zip(batches, actual["batch_gains"]):
                    near(u, v)
                for name, values in by_name.items():
                    near(actual["dps"][name], values.mean())
                family = max(180, s["test_target"])
                threshold = float(t.ppf(1.0 - 0.05 / family, cnt - 1))
                low = delta.mean() - threshold * delta.std(ddof=1) / np.sqrt(cnt)
                near(actual["lower_over_base"], low / scale)
                check(actual["family"] == family, "multiplicity correction")
                plan_sd = s["specs"][k]["dev"]["sd"]
                power = float(nct.sf(threshold, cnt - 1, math.sqrt(cnt) * 0.005 / plan_sd))
                near(power, actual["power"])
                eligible = (
                    split == "test"
                    and not protocol["dry"]
                    and s["test_done"] == len(entries)
                    and n >= 200
                    and power >= 0.90
                )
                check(eligible == actual["formal"], "insufficient power")
                check(
                    actual["passed"]
                    == (
                        bool(low > 0 and min(batches) > 0 and pred.mean() >= scale * 1.005)
                        if eligible
                        else None
                    ),
                    "acceptance classification",
                )
                earnings[k].append(independent_ratio)
                native_sums[k] += cnt
    check(observed == s[split + "_done"], "partial ledger")
    if split == "dev":
        for k, amount in evaluated.items():
            check(amount == s["counts"][k + "/dev"], "development total")
        for k, v in choices.items():
            who = s["specs"][k]["dev"]["chosen"]

            def utility(name, scores=v):
                vec = np.array(scores[name])
                return float(vec.mean() + 0.16 * np.percentile(vec, 20) + 0.035 * min(vec))

            allowed = ("leader", "bc", "s1", "damped")
            if "lineage" in protocol:
                allowed += ("previous",)
            check(set(v) == {"native", "v1", *allowed}, "invalid dev shortlist")
            chosen = max(allowed, key=utility)
            if "lineage" in protocol and (
                utility(chosen) <= utility("previous")
                or np.mean(v[chosen]) <= np.mean(v["previous"])
                or np.percentile(v[chosen], 10) < np.percentile(v["previous"], 10) - 0.005
            ):
                chosen = "previous"
            check(who == chosen, "test-driven checkpoint choice")
            if protocol.get("compare_proposal"):
                heads = lock["models"][k]
                available = [name for name in allowed
                             if heads[name + ".head"] != heads["previous.head"]]
                alternate = max(available, key=utility)
                check(s["specs"][k]["dev"]["proposal"] == alternate
                      and s["specs"][k]["files"]["proposal.head"] == heads[alternate + ".head"]
                      and (who == "previous" or heads[who + ".head"] == heads[alternate + ".head"]),
                      "proposal differs from pre-registered DEV selection")
            near(s["specs"][k]["dev"]["sd"], max(0.0001, max(sd[k][who])) * 1.10)
            check(
                s["specs"][k]["files"]["v2.head"] == lock["models"][k][who + ".head"],
                "submission not on dev shortlist",
            )
    if split == "test":
        for k, v in earnings.items():
            diff = np.array(v)
            a = report["specs"][k]["all"]
            near(a["gain"], diff.mean())
            near(a["p10"], np.percentile(diff, 10))
            near(a["worst"], diff.min())
            near(a["drop_rate"], np.mean(diff < 0))
            check(a["pairs"] == native_sums[k], "primary pairs")
    return dict(
        cells=observed,
        planned=len(entries),
        prefix_pairs=shots,
        episodes=dict(evaluated),
        paired=sum(native_sums.values()),
        seeds=seeds,
    )


def verify_lineage(panel, protocol, state):
    from .sampling.lineage import manifests, reject_reuse, check_ordinal

    record = protocol["lineage"]
    check(digest(panel / "exclude.json") == record["exclusions"], "wrong exclusion file")
    blocked = read(panel / "exclude.json")
    parts = manifests(panel, protocol)
    check(set(record["records"]) == set(protocol["specs"]) == set(blocked), "lineage roster")
    if not protocol["dry"]:
        check_ordinal(protocol["nonce"], record["ancestors"])
    for k, item in record["records"].items():
        reject_reuse(
            {split: manifest[k] for split, manifest in parts.items()}, blocked[k], dry=protocol["dry"]
        )
        base = panel / "bases" / k
        for name, sha in item["actors"].items():
            check(
                name in ("v1.rly", "previous.head")
                and sha == digest(base / name) == state["specs"][k]["files"][name],
                "inherited actor changed",
            )
        path = base / "supervised.npz"
        check(
            digest(path) == item["memory"]["sha"] and state["specs"][k]["transferred"] == item["memory"],
            "supervised replay not inherited",
        )
        with np.load(path, allow_pickle=False) as archive:
            check(
                all(
                    role in ("teacher", "dagger")
                    and cid.startswith("train_")
                    and file not in blocked[k]["protected_profiles"]
                    and vector not in blocked[k]["protected_vectors"]
                    for role, cid, file, vector in archive["tags"]
                ),
                "prior evaluation reused",
            )
            steps = archive["steps"]
            if third(protocol):
                check(not steps["target_scores"].any(), "stale aim scores")
                if record["migration"] == "skill_only_single_target":
                    check(np.all(steps["z"][:, 5] == 1)
                          and not steps["target_mask"].any()
                          and np.all(steps["label_cast"] == -1)
                          and np.all(steps["cast"] == -1)
                          and not steps["m"].any(), "invented target history")
            check(
                len(steps) == item["memory"]["rows"]
                and all(not steps[f].any() for f in ("q", "lp", "value", "target")),
                "stale PPO information",
            )


def verify_mode_audit(root, protocol, fingerprint, delivery):
    """Only the per-role QA receipt is required here. No benchmark data enter this check."""
    if not protocol.get("compare_proposal") or "evolution/second/ops/roster_probe.py" not in delivery["files"]:
        return None
    folder = root / "archive/smoke"
    report = read(folder / "coverage.json")
    trial = read(folder / "state.json")
    check(report["protocol"] == fingerprint and report["complete"] and not report["failures"]
          and report["engines"] == protocol["engines"]
          and report["start"] == 0 and report["end"] is None
          and report["checked"] == sum(protocol["train_size"].values())
          and set(report["summary"]) == set(protocol["specs"])
          and trial["protocol"] == delivery["pilot"] and trial["phase"] == "complete",
          "missing pre-training probe")
    for k, row in report["summary"].items():
        files = trial["specs"].get(k, {}).get("files", {})
        source = "pilot" if files else "previous"
        held = protocol["lineage"]["records"][k]["actors"]["previous.head"]
        check(row["source"] == source and row["head"] == files.get("bc.head", held)
              and row["profiles"] == protocol["train_size"][k] and row["fights"] == 5 * row["profiles"]
              and min(row["demo_actions"], row["policy_actions"]) > 0,
              "inconsistent cross-mode evidence for " + k)
    return dict(profiles=report["checked"], fights=5 * report["checked"], seconds=report["elapsed"],
                pilot_specs=len(trial["specs"]), sha=digest(folder / "coverage.json"),
                pilot_sha=digest(folder / "state.json"))


def validate(root, *, write=True):
    from .review.search_audit import validate_train
    from .review.manifest_audit import verify_inputs
    from .review.exposure import inspect_memory

    panel = root / "panel"
    out = root / "archive/run" if (root / "archive/run").is_dir() else root / "results"
    s = read(out / "state.json")
    check(s["phase"] in ("complete", "partial") and "test_lock" in s, "do not unblind active run")
    protocol = read(panel / "protocol.json")
    check(
        digest(panel / "protocol.json")
        == s["protocol"]
        == (panel / "protocol.sha256").read_text().strip(),
        "panel identity",
    )
    check(
        protocol["gate"] == SPEC_GATE and protocol_valid(protocol),
        "unexpected design",
    )
    if "lineage" in protocol:
        verify_lineage(panel, protocol, s)
    check(
        identity(files_at(panel / "train")) == protocol["splits"]["train"]
        and identity(files_at(panel / "bases")) == protocol["base_hash"],
        "panel changed",
    )
    for name in ["test", "dev"]:
        check(digest(panel / (name + ".zip")) == protocol["splits"][name], "changed evaluation fixture")
    for item, file in [("results", "results.json"), ("ranking", "ranking.csv")]:
        check(digest(out / file) == s["artifacts"][item], "final artifact")
    report = read(out / "results.json")
    check(report["protocol"] == s["protocol"] and report["source"] == s["source"], "report identity")
    check(set(protocol["specs"]) == set(s["specs"]) == set(report["specs"]), "missing specialization")
    mode_audit = None
    if not protocol["dry"]:
        check(len(s["specs"]) == 27 and s["duration"] == protocol.get("budget_s", 7200),
              "production size")
        delivery = read(root / "delivery.json")
        mode_audit = verify_mode_audit(root, protocol, s["protocol"], delivery)
        for name, sha in delivery["files"].items():
            check(digest(root / "src" / name) == sha, "training code changed")
        check(delivery["protocol"] == s["protocol"], "wrong deployment protocol")
        # Match the exact deployed source tree, not a later local update.
        tracked = {
            name.removeprefix("evolution/"): sha
            for name, sha in delivery["files"].items()
            if name.startswith("evolution/")
            and not name.startswith("evolution/second/ops/")
            and name not in ("evolution/arena/__init__.py", "evolution/second/__init__.py")
        }
        check(identity(tracked) == s["source"], "controller fingerprint")
    validate_log(out, s)
    rows = chronology(out, s)
    training = train_audit(out, s, protocol, rows)
    search = validate_train(out, s, protocol)
    inputs = verify_inputs(panel, protocol)
    exposure = inspect_memory(panel, out, protocol, s)
    sections = {}
    seeds = []
    for name in ("dev", "test", "extra"):
        checkup = eval_audit(out, s, protocol, report, name)
        if not checkup:
            continue
        seeds += checkup.pop("seeds")
        sections[name] = checkup
    seeds.sort()
    check(all(l[1] < r[0] for l, r in zip(seeds, seeds[1:])), "overlapping batches")
    total = 0
    for k, r in report["specs"].items():
        check(digest(out / "actors" / (k + ".relay")) == r["model"]["sha"], "actor bundle")
        total += training[k]["games"] + sum(a["episodes"].get(k, 0) for a in sections.values())
        check(
            sum(a["episodes"].get(k, 0) for name, a in sections.items() if name != "dev")
            == s["counts"].get(k + "/test", 0),
            "test total",
        )
    check(total == s["counts"]["episodes"] == report["counts"]["episodes"], "simulation total")
    check(sum(row["dagger"] for row in training.values()) == s["counts"]["labels"], "supervised count")
    check(search["total"]["ppo"] == sum(r["ppo"] for r in training.values()), "PPO count")
    result = dict(
        valid=True,
        protocol=s["protocol"],
        dry=protocol["dry"],
        phase=s["phase"],
        elapsed=s["elapsed"],
        stages=s["stages"],
        checkpoints=len(rows),
        model_count=len(s["specs"]),
        training=training,
        search=search,
        inputs=inputs,
        exposure=exposure,
        verification=sections,
        episodes=total,
        seed_blocks=len(seeds),
        retries=s["retries"],
    )
    if mode_audit is not None:
        result["mode_audit"] = mode_audit
    if write:
        save(root / "verified.json", result)
    return result


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("root", type=Path)
    value = validate(arg.parse_args().root)
    print(
        "Verified",
        value["model_count"],
        "actors",
        value["episodes"],
        "episodes",
        value["seed_blocks"],
        "blocks",
    )
