"""Local-only PDF rendering with interactive and print layout checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright


def inspect(browser, path, shots, engine):
    issues = []
    ctx = browser.new_context(
        viewport={"width": 1440, "height": 1100},
        locale="zh-CN",
        device_scale_factor=1,
        reduced_motion="reduce",
        offline=True,
    )
    page = ctx.new_page()
    page.on("pageerror", lambda msg: issues.append(str(msg)[:180]))
    page.on(
        "request",
        lambda request: (
            issues.append("external request")
            if request.url.startswith(("http:", "https:"))
            else None
        ),
    )
    page.goto(path.as_uri(), wait_until="load")
    assert not issues, issues
    page.wait_for_selector('body[data-ready="yes"]', timeout=5000)
    counts = page.evaluate(
        """()=>[roster.length, document.querySelectorAll('[data-spec]').length,roster.reduce((n,s)=>n+s.cases.length,0)]"""
    )
    assert counts[0] == counts[1] and counts[0] and counts[2]

    def capture(name):
        if shots:
            page.screenshot(path=path.parent / (name + "-" + engine + ".png"))

    capture("overview")
    for value in ("p10", "worst", "drop_rate", "games", "gain"):
        page.select_option("#sort", value)
    for value in (
        "waves",
        "in_domain",
        "talent",
        "gear",
        "joint",
        "low",
        "takeover",
        "ordinary",
        "one",
        "all",
    ):
        page.select_option("#subgroup", value)
        assert page.evaluate(
            """()=>document.querySelectorAll("[data-spec]").length===roster.filter(r=>$("subgroup").value==="all"||r.groups[$("subgroup").value]).length"""
        )
    page.locator("[data-spec] .tablelink").first.click()
    assert page.evaluate(
        """()=>location.hash==="#inspect"&&$("picker").value===chosen"""
    )
    for k in page.evaluate("()=>roster.map(r=>r.key)"):
        page.select_option("#picker", k)
        assert page.evaluate(
            """()=>document.querySelectorAll("[data-case]").length===d.specs[chosen].cases.length&&!!$("curve").querySelector("svg")"""
        )
        assert page.evaluate(
            """()=>document.querySelector("[data-case]").dataset.case===d.specs[chosen].worst"""
        )
        page.locator("[data-case] .tablelink").last.click()
        assert page.evaluate(
            """()=>document.querySelector("#case-info h3").textContent.includes(caseID)"""
        )
        page.eval_on_selector(
            "#step", "e=>{e.value='0';e.dispatchEvent(new Event('input'))}"
        )
        assert page.evaluate("()=>step===0")
    page.select_option("#picker", page.evaluate("()=>defaultID"))
    page.evaluate('()=>$("inspect").scrollIntoView()')
    capture("inspect")
    page.evaluate('()=>$("trace").scrollIntoView()')
    capture("trace")
    page.evaluate("()=>window.scrollTo(0,0)")
    for width in (1024, 768, 400, 360, 320):
        page.set_viewport_size({"width": width, "height": 800})
        page.evaluate("()=>draw()")
        assert page.evaluate(
            "()=>document.documentElement.scrollWidth<=innerWidth+1"
        ), ("overflow", width)
        if width == 400:
            capture("mobile")
    result = {
        "specs": counts[0],
        "cases": counts[2],
        "errors": issues,
        "engine": engine,
    }
    if engine == "chromium":
        page.set_viewport_size({"width": 996, "height": 1220})
        page.emulate_media(media="print")
        page.evaluate("()=>document.fonts.ready")
        bounds = page.evaluate("""()=> Array.from(document.querySelectorAll('.sheet')).map(x=>{
        const b=x.querySelector('.bodybox').getBoundingClientRect(),f=x.querySelector('.sheetfoot').getBoundingClientRect();
        return {page:x.dataset.sheet,margin:Math.floor(f.top-b.bottom),overflow:x.scrollWidth-x.clientWidth}
        })""")
        result["print"] = bounds
        if shots:
            for j in range(len(bounds)):
                page.locator(".sheet").nth(j).screenshot(
                    path=path.parent / f"page-{j + 1}.png"
                )
        assert all(x["margin"] > 0 and x["overflow"] <= 1 for x in bounds), bounds
        page.pdf(
            path=path.with_suffix(".pdf"),
            format="A4",
            print_background=True,
            prefer_css_page_size=True,
            tagged=True,
        )
    assert not issues, issues
    ctx.close()
    return result


def render(folder, shots=False, webkit=False):
    path = (folder / "Relay-APL.html").resolve()
    reports = []
    with sync_playwright() as p:
        for engine in ["chromium", "webkit"] if webkit else ["chromium"]:
            local = Path("build/reset-browser/webkit").resolve()
            b = getattr(p, engine).launch(
                executable_path=str(local) if engine == "webkit" and local.is_file() else None
            )
            try:
                reports.append(inspect(b, path, shots, engine))
            finally:
                b.close()
    (folder / "browser.json").write_text(json.dumps(reports, indent=2))
    print(reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--shots", action="store_true")
    p.add_argument("--webkit", action="store_true")
    opts = p.parse_args()
    render(opts.folder, opts.shots, opts.webkit)
