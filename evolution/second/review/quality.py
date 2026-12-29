"""Cross-check report formats against the verified campaign, including per-cell scores."""

from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import re
import unicodedata
import zipfile
from ..design import check, digest, read, save


def near(a, b):
    if b is None:
        check(a is None, "unexpected value in a cell with no observation")
        return
    check(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), "exported number changed")


def verify_updates(title, v, specs, pending):
    name = v[0]
    r = specs[name]
    if title == "增量训练":
        pending[title].remove(name)
        expected = [
            r["configs"]["train_configs"],
            r["training"]["games"],
            r["generations"],
            r["cpu"],
            r["cpu_share"],
            r["cpu_goal"],
            r["v1"],
            r["previous"],
            r["proposal"],
            r["all"]["gain"],
        ]
        for key in ("paired_previous", "paired_proposal"):
            value = (r.get(key) or {}).get("mean")
            expected.append(None if value is None else value * 100)
        check(
            v[14] == ("沿用上轮" if r["retained"] else r["winner"])
            and v[15] == r["proposal_name"]
            and v[16] == r["heads"]["v2"]["head"]
            and v[17] == len(r["heads"]["v2"]["direct_skills"]),
            "wrong weight or origin",
        )
        observed = v[2:14]
    elif title == "施法目标":
        pending[title].remove(name)
        stats = r["supervision"]
        expected = [
            stats.get(key, 0)
            for key in (
                "teacher_directed",
                "teacher_choice",
                "teacher_secondary",
                "teacher_explicit",
                "dagger_directed",
                "dagger_choice",
                "dagger_secondary",
                "dagger_explicit",
                "policy_secondary",
                "policy_explicit",
                "correct_target_only",
            )
        ]
        observed = v[1:]
    elif title == "同场对照":
        cell = pending[title].pop((name, v[1]))
        expected = [cell["pairs"]] + [
            cell["dps"].get(k) for k in ("native", "v1", "previous", "proposal", "v2")
        ]
        expected.extend(cell["gains"].get(k) for k in ("v1", "previous", "proposal"))
        expected.append(cell["gain"])
        for key in ("previous", "proposal", "no_targets"):
            value = cell.get("comparisons", {}).get(key)
            expected.append(None if not value else value["gain"] * 100)
        observed = v[5:]
    else:
        denom, count, unit, values = pending[title].pop((name, v[1], v[2]))
        check(
            v[3:6] == [denom, count, "%" if unit == "rate" else "次或层"],
            "mechanic units",
        )
        expected = [values.get(key) for key in ("previous", "proposal", "v2")]
        for i in (2, 1):
            expected.append(
                None
                if None in (expected[0], expected[i])
                else expected[i] - expected[0]
            )
        if unit == "rate":
            expected = [None if x is None else x * 100 for x in expected]
        observed = v[6:]
    for a, b in zip(observed, expected, strict=True):
        near(a, b)


def check_workbook(file, d):
    from openpyxl import load_workbook

    by_name = {r["name"]: r for r in d["specs"].values()}
    cells = {(s["name"], c["cid"]): c for s in by_name.values() for c in s["cases"]}
    original = cells.copy()
    replicated = {
        (s["name"], c["cid"]): c for s in by_name.values() for c in s["extras"]
    }
    seed_rows = {
        (name, cid, group): c
        for group, matrix in (("主盲测", cells), ("独立复测", replicated))
        for (name, cid), c in matrix.items()
    }
    counts = len(cells), len(replicated)
    pending = {}
    if d.get("third"):
        from .changes import compare

        pending = {
            "增量训练": set(by_name),
            "施法目标": set(by_name),
            "同场对照": cells.copy(),
        }
        events = {
            (r["name"], context, label): (denom, n, unit, values)
            for r, context, label, unit, denom, n, values in compare(
                by_name.values(), full=True
            )
        }
        if events:
            pending["机制诊断"] = events
    with zipfile.ZipFile(file) as z:
        check(
            not any(name.startswith("xl/externalLinks") for name in z.namelist()),
            "external spreadsheet link",
        )
        check(z.testzip() is None, "corrupt spreadsheet")
    doc = load_workbook(file, read_only=True)
    lengths = {}
    seen = set()
    for ws in doc:
        size = 0
        for row in ws.iter_rows():
            size += 1
            check(
                not any(cell.data_type in ("e", "f") for cell in row),
                "unexpected worksheet formula or error",
            )
            if size > 4 and ws.title in pending:
                verify_updates(ws.title, [cell.value for cell in row], by_name, pending)
                continue
            if size <= 4 or ws.title not in (
                "专精结果",
                "主盲测",
                "配对种子",
                "补充复测",
            ):
                continue
            v = [a.value for a in row]
            if ws.title == "专精结果":
                check(v[0] not in seen, "duplicated spec")
                seen.add(v[0])
                r = by_name[v[0]]
                near(v[4], r["training"]["games"])
                near(v[9], r["all"]["pairs"])
                near(v[10], r["v1"])
                near(v[11], r["all"]["gain"])
                near(v[12], r["change"] * 100)
                for col, k in ((15, "p10"), (16, "worst"), (17, "drop_rate")):
                    near(v[col], r["all"][k])
            elif ws.title == "配对种子":
                r = by_name[v[0]]
                anchor = original[v[0], v[1]]
                c = seed_rows.pop((v[0], v[1], v[2]))
                check(
                    v[3:8] == [c["per_batch"], c["stride"], *c["bases"]],
                    "seed block mismatch",
                )
                check(
                    v[8:]
                    == [
                        c["uid"],
                        anchor["talent_digest"],
                        anchor["gear_digest"],
                        anchor["profile_digest"],
                        r["model"]["sha"],
                        r["key"],
                    ],
                    "paired input mismatch",
                )
            elif ws.title == "补充复测":
                c = replicated.pop((v[0], v[1]))
                expected = [
                    original[v[0], v[1]]["gain"],
                    c["gain"],
                    c["pairs"],
                    *c["batch_gains"],
                    c["dps"]["native"],
                    c["dps"]["v2"],
                    c["lower_over_base"],
                ]
                for observed, target in zip(v[3:], expected, strict=True):
                    near(observed, target)
            else:
                c = cells.pop((v[0], v[1]))
                for col, k in ((13, "native"), (14, "v1"), (15, "v2")):
                    near(v[col], c["dps"][k])
                near(v[17], c["gain"])
        lengths[ws.title] = size - 4
    doc.close()
    check(
        all(key in lengths and not missing for key, missing in pending.items()),
        "missing update rows",
    )
    check(
        seen == set(by_name) and not cells and "主盲测" in lengths,
        "incomplete workbook",
    )
    for key in ("专精结果", "泛化", "训练覆盖", "训练场次", "特征审计"):
        check(lengths[key] == len(seen), "wrong worksheet length " + key)
    if "inference" in d:
        check(lengths["推理一致性"] == len(seen), "incomplete C++ audit")
    check(
        lengths["最差配置复测"]
        == sum(len(s["worst_replay"]) for s in by_name.values()),
        "incomplete paired diagnostics",
    )
    if "exposure" in d["proof"]:
        check(
            lengths["监督覆盖"] == len(seen)
            and lengths["动作覆盖"] == d["proof"]["exposure"]["total"]["slots"],
            "incomplete supervision audit",
        )
    if "postflight" in d:
        check(
            lengths["起手回放"] == 3 * d["postflight"]["trials"]
            and lengths["封装接管"] == len(seen),
            "postflight coverage",
        )
    check(
        not seed_rows
        and not replicated
        and (lengths["主盲测"], lengths.get("补充复测", 0)) == counts
        and lengths["配对种子"] == sum(counts),
        "seed coverage",
    )
    check(
        lengths["每代记录"] == sum(len(x["gen"]) for x in by_name.values()),
        "generation coverage",
    )
    return {
        "sheets": len(lengths),
        "numeric_cells_verified": lengths["主盲测"],
        "replication_cells_verified": counts[1],
        "seed_cells_verified": sum(counts),
        "specs": len(seen),
        "rows": lengths,
    }


def printable_cjk(file):
    """Repair Chromium's CJK radical aliases in the selection/search map only."""
    from pypdf import PdfReader, PdfWriter

    pdf = PdfReader(file)
    body = [p.get_contents().get_data() for p in pdf.pages]
    doc = PdfWriter(clone_from=pdf)
    changed = 0

    def canonical(match):
        c = chr(int(match.group(2), 16))
        glyph = {"⻅": "见", "⻔": "门", "⻚": "页", "⻛": "风"}.get(
            c, unicodedata.normalize("NFKC", c)
        )
        if len(glyph) == 1 and 0x4E00 <= ord(glyph) <= 0x9FFF:
            return match.group(1) + f"<{ord(glyph):04X}>".encode()
        return match.group(0)

    for page in doc.pages:
        for font in page["/Resources"]["/Font"].values():
            font = font.get_object()
            if "/ToUnicode" not in font:
                continue
            cmap = font["/ToUnicode"]
            data = cmap.get_data()
            after = re.sub(
                rb"^(<[A-Fa-f0-9]+> +)<(2[EeFf][0-9a-fA-F]{2})>$",
                canonical,
                data,
                flags=re.M,
            )
            if data != after:
                cmap.set_data(after)
                changed += 1
    if changed:
        tmp = file.with_suffix(".canonical.pdf")
        doc.write(tmp)
        trial = PdfReader(tmp)
        check(
            [p.get_contents().get_data() for p in trial.pages] == body,
            "unexpected PDF page changes",
        )
        tmp.replace(file)


def check_pdf(file, d):
    from pypdf import PdfReader

    printable_cjk(file)

    pdf = PdfReader(file)
    check(len(pdf.pages) == (6 if d.get("third") else 4), "page count")
    names = set()
    for page in pdf.pages:
        # Some PDF fonts export the two hex characters 'ff' as a ligature.
        t = re.sub(r"\s+", "", page.extract_text().replace("\ufb00", "ff"))
        check(d["protocol"][:14] in t and "Relay" in t, "stale PDF")
        for spec in d["specs"].values():
            if spec["name"] in t:
                names.add(spec["name"])
    check(len(names) == len(d["specs"]), "missing PDF specialist names")
    return {"pages": len(pdf.pages), "specs": len(names)}


def check_html(file, d):
    s = file.read_text()
    check(
        not re.search(r"<(?:img|link|script|iframe)\b[^>]*\s(?:href|src)\s*=", s, re.I),
        "external content",
    )
    meta = json.loads(
        s.split('<script id="record" type="application/json">', 1)[1].split(
            "</script>", 1
        )[0]
    )
    check(
        d["protocol"] == meta["protocol"] and set(d["specs"]) == set(meta["specs"]),
        "stale report",
    )
    for k, item in d["specs"].items():
        slim = meta["specs"][k]
        check(
            item["all"] == slim["all"] and item["gen"] == slim["gen"],
            "score discrepancy",
        )
        for a, b in zip(item["cases"], slim["cases"], strict=True):
            check(
                all(
                    a[name] == b[name]
                    for name in ("cid", "scene", "gain", "dps", "formal", "passed")
                ),
                "cell discrepancy",
            )
    return {
        "specs": len(meta["specs"]),
        "cells": sum(len(s["cases"]) for s in meta["specs"].values()),
    }


def confirm(root, folder):
    r = root / "review"
    d = read(r / "data.json")
    check(
        d["proof"] == read(root / "verified.json") and d["proof"]["valid"],
        "audit mismatch",
    )
    names = ["Relay-APL.xlsx", "Relay-APL.html", "data.json", "Relay-APL.md"]
    if d.get("has_proposal"):
        from ..mechanics.report import verify_locked

        verify_locked(r / "mechanics", root)
        names.append("mechanics/report.md")
    result = dict(
        protocol=d["protocol"],
        dry=d["proof"]["dry"],
        html=check_html(r / names[1], d),
        workbook=check_workbook(r / names[0], d),
    )
    if (r / "Relay-APL.pdf").is_file():
        result["pdf"] = check_pdf(r / "Relay-APL.pdf", d)
        names += ["Relay-APL.pdf", "browser.json"]
        pages = read(r / "browser.json")
        check(
            all(
                not w["errors"]
                and w["specs"] == len(d["specs"])
                and w["cases"] == result["html"]["cells"]
                for w in pages
            ),
            "browser report",
        )
        result["browsers"] = [v["engine"] for v in pages]
    result["files"] = {n: digest(r / n) for n in names}
    save(folder / "report-qa.json", result)
    print(
        "Verified",
        result["html"]["specs"],
        "models,",
        result["html"]["cells"],
        "cells,",
        result["workbook"]["sheets"],
        "worksheets,",
        result.get("browsers", []),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    confirm(args.root, args.root / "release")
