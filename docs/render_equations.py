"""Render the numbered LaTeX displays for the README using local MathJax and Playwright."""
import argparse
from hashlib import sha256
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
MATHJAX_SHA256 = "a4354ff94fd868aea0cc6eaaa79a57fda0588646fc46ee3700a349ee0a11cbe6"
NAMES = ("state", "action", "target", "loss", "return", "gain")


def equations():
    tex = (ROOT / "equations.tex").read_text(encoding="utf-8")
    matches = re.findall(r"\\begin\{equation\}(.*?)\\tag\{(\d+)\}\s*\\end\{equation\}", tex, re.S)
    if [int(m[1]) for m in matches] != list(range(1, len(NAMES) + 1)):
        raise ValueError("Missing or nonconsecutive equation numbers")
    return [(name, body.strip(), number) for name, (body, number) in zip(NAMES, matches)]


def render(page, source, number):
    # Convert glyphs to paths before capture. All displays have the same physical type size.
    return page.evaluate(r"""async ([tex, tag]) => {
        const equation = await MathJax.tex2svgPromise(tex, {display: true});
        if (equation.querySelector('[data-mml-node="merror"]')) throw Error(tex);
        const svg = equation.querySelector("svg");
        const view = svg.viewBox.baseVal;
        const scale = 28 / 1000;
        const w = view.width * scale, h = view.height * scale;
        if (w > 528) throw Error('Formula too wide: ' + w);
        svg.setAttribute("width", w);
        svg.setAttribute("height", h);
        document.body.replaceChildren(svg);
        const num = document.createElement("span");
        num.textContent = "(" + tag + ")";
        document.body.append(num);
        return Math.ceil(h + 32);
    }""", [source, number])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mathjax", type=Path, help="local MathJax 3.2.2 es5/tex-svg-full.js")
    args = ap.parse_args()
    js = args.mathjax.read_bytes()
    if sha256(js).hexdigest() != MATHJAX_SHA256:
        raise ValueError("Use the pinned MathJax distribution")
    from playwright.sync_api import sync_playwright
    out = ROOT / "equations"
    out.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 616, "height": 240})
        page.route("**/*", lambda route: route.abort())
        page.set_content("""<!doctype html><meta charset="utf-8">
            <style>body {background:#fff;color:#172e44;margin:0;height:100vh;display:flex;
              align-items:center;justify-content:center}
            span {position:absolute;right:12px;color:#425970;font:22px serif}</style>
            <script>window.MathJax={startup:{typeset:false},svg:{fontCache:"none"}}</script>""")
        page.add_script_tag(content=js.decode("utf-8"))
        page.evaluate("MathJax.startup.promise")
        for name, source, number in equations():
            height = render(page, source, number)
            page.set_viewport_size({"width": 616, "height": height})
            page.screenshot(path=out / (name + ".png"))
        browser.close()


if __name__ == "__main__":
    main()
