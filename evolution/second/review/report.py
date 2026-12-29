"""Export the experiment from one verified local folder, without network I/O."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from ..design import atomic, check, save
from . import data, diagnostics, workbook, brief

HERE = Path(__file__).parent


def html_view(d):
    """Compact subset of the audited data. No credentials or remote URLs."""
    payload = {
        k: v
        for k, v in d.items()
        if k
        not in (
            "specs",
            "meter",
            "cpu",
            "proof",
            "inference",
            "postflight",
            "behavior",
            "target_audit",
            "roundtrip",
            "kit",
        )
    }
    payload.pop("character_replay", None)
    payload["proof"] = {
        k: v
        for k, v in d["proof"].items()
        if k not in ("training", "inputs", "exposure")
    }
    payload["cpu"] = {k: v for k, v in d["cpu"].items() if k != "intervals"}
    payload.update(groups=data.GROUPS, reasons=data.REASONS, sources=data.SOURCES)
    payload["specs"] = {}
    for k, spec in d["specs"].items():
        compact = {
            name: x
            for name, x in spec.items()
            if name
            not in (
                "dev_cases",
                "strata",
                "by_domain",
                "worst_replay",
                "cases",
                "extras",
                "resource_waste",
                "counts",
                "timing",
            )
        }
        compact["cases"] = [
            {
                **{
                    name: c[name]
                    for name in (
                        "cid",
                        "scene",
                        "kind",
                        "ilvl",
                        "hero_name",
                        "description",
                        "dps",
                        "gains",
                        "pairs",
                        "per_batch",
                        "gain",
                        "lower_over_base",
                        "formal",
                        "passed",
                        "reasons",
                        "power",
                        "required_n",
                        "batch_gains",
                    )
                },
                "actual_switch": c.get("actual_switch"),
                "metrics": {"suffix_gain": c["metrics"].get("suffix_gain")},
            }
            for c in spec["cases"]
        ]
        payload["specs"][k] = compact
    return payload


def build_html(d):
    view = html_view(d)
    metadata = json.dumps(
        view, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    fields = {
        "CSS": (HERE / "field.css").read_text(),
        "SCRIPT": (HERE / "field.js").read_text(),
        "DATA": metadata.replace("&", r"\u0026")
        .replace("<", r"\u003c")
        .replace(">", r"\u003e"),
    }
    text = (HERE / "field.html").read_text()
    for key, src in fields.items():
        flag = "/*RELAY_" + key + "*/"
        check(text.count(flag) == 1, "missing template field")
        text = text.replace(flag, src)
    return text.encode()


def emit(
    root, folder, *, pdf=False, browser="build/report-qa-venv/bin/python", shots=False
):
    d = diagnostics.diagnose(root, data.summarize(root))
    folder.mkdir(exist_ok=True, parents=True)
    atomic(folder / "Relay-APL.html", build_html(d))
    atomic(folder / "Relay-APL.md", brief.text(d).encode())
    save(folder / "data.json", d)
    workbook.render(folder / "Relay-APL.xlsx", d)
    if pdf:
        subprocess.run(
            [
                str(browser),
                "-B",
                str(HERE / "print_report.py"),
                str(folder),
                *(["--shots"] if shots else []),
            ],
            check=True,
        )
    return d


def main():
    os.umask(0o077)
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("campaign", type=Path)
    arg.add_argument("--out", type=Path)
    arg.add_argument("--pdf", action="store_true")
    arg.add_argument(
        "--browser", type=Path, default=Path("build/report-qa-venv/bin/python")
    )
    arg.add_argument("--shots", action="store_true")
    args = arg.parse_args()
    root = args.campaign.resolve()
    folder = args.out or root / "review"
    d = emit(root, folder, pdf=args.pdf, browser=args.browser, shots=args.shots)
    print("Validated", len(d["specs"]), "policies in", folder)


if __name__ == "__main__":
    main()
