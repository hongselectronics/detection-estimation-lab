"""Run every tutorial and publish it as a notebook (notebooks/) and a web page (docs/tutorials/).

The .py files in tutorials/ are the only source. Edit those, then run:  python tools/build_tutorials.py
Pass numbers to rebuild a few:  python tools/build_tutorials.py 6 9
"""
import base64
import html
import os
import re
import sys
from pathlib import Path

import jupytext
import markdown
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
REPO = "hongselectronics/detection-estimation-lab"
SETUP = """# Installs the toolbox where it is missing, for example on Colab. Does nothing otherwise.
import importlib.util, subprocess, sys
if importlib.util.find_spec("delab") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/%s"])""" % REPO
OUT_NB, OUT_WEB = ROOT / "notebooks", ROOT / "docs" / "tutorials"
os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="../vendor/katex/katex.min.css">
<link rel="stylesheet" href="../css/site.css">
</head>
<body class="tutorial">
<header class="top"><a class="home" href="../index.html">Detection &amp; Estimation Lab</a>
<nav><a href="../index.html#demos">Demos</a><a href="../index.html#tutorials">Tutorials</a><a href="../api.html">API</a></nav></header>
<main>
<p class="links"><a href="{colab}">Run in Colab</a><a href="{source}">Source on GitHub</a></p>
{body}
<nav class="pager">{prev}{next}</nav>
</main>
<script src="../vendor/katex/katex.min.js"></script>
<script src="../vendor/katex/auto-render.min.js"></script>
<script>renderMathInElement(document.body,{{delimiters:[{{left:"$$",right:"$$",display:true}},{{left:"$",right:"$",display:false}}],throwOnError:false}});</script>
</body>
</html>
"""


def md(text):
    """Markdown to HTML with the TeX kept out of Markdown's way."""
    keep = []

    def stash(m):
        keep.append(html.escape(m.group(0), quote=False))
        return f"MATHx{len(keep) - 1}xMATH"

    text = re.sub(r"\$\$.+?\$\$|\$[^$\n]+?\$", stash, text, flags=re.S)
    out = markdown.markdown(text, extensions=["tables", "sane_lists"])
    return re.sub(r"MATHx(\d+)xMATH", lambda m: keep[int(m.group(1))], out)


def highlight(code):
    """Just enough colouring to separate comments and strings from code."""
    parts = re.split(r"(#[^\n]*|f?\"[^\"\n]*\"|'[^'\n]*')", code)
    cls = lambda p: "c" if p.startswith("#") else "s"
    return "".join(f'<span class="{cls(p)}">{html.escape(p)}</span>' if i % 2 else html.escape(p) for i, p in enumerate(parts))


def main(only):
    OUT_NB.mkdir(exist_ok=True)
    OUT_WEB.mkdir(parents=True, exist_ok=True)
    files = sorted((ROOT / "tutorials").glob("[0-9]*.py"))
    titles = {f.stem: re.search(r"^# # (.+)$", f.read_text(encoding="utf-8"), re.M).group(1) for f in files}
    for i, f in enumerate(files):
        if only and int(f.stem[:2]) not in only:
            continue
        nb = jupytext.read(f)
        nb.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
        NotebookClient(nb, timeout=600, kernel_name="python3").execute()
        for n, c in enumerate(nb.cells):
            c["id"] = f"cell-{n}"
            c.metadata.pop("execution", None)
        body, answer_open = [], False
        for c in nb.cells:
            if c.cell_type == "markdown":
                text = c.source
                if answer_open and re.match(r"#{2,3} (?!Answer)", text.lstrip()):          # the next heading ends an answer
                    body.append("</details>")
                    answer_open = False
                if "### Answer" in text:                                               # answers are folded away on the web page
                    head, _, rest = text.partition("### Answer")
                    body.append(md(head) + "<details><summary>Show the answer</summary>" + md(rest))
                    answer_open = True
                    continue
                if answer_open and "\n## " in text:                                     # an answer cell that also starts the next section
                    inside, _, after = text.partition("\n## ")
                    body.append(md(inside) + "</details>" + md("## " + after))
                    answer_open = False
                    continue
                body.append(md(text))
                continue
            body.append(f"<pre class='code'><code>{highlight(c.source)}</code></pre>")
            for o in c.outputs:
                if o.output_type == "stream" and o.name == "stdout":
                    body.append(f"<pre class='out'>{html.escape(o.text.rstrip())}</pre>")
                elif "data" in o and "image/png" in o.data:
                    img = OUT_WEB / f"{f.stem}-{sum('<img' in b for b in body) + 1}.png"
                    img.write_bytes(base64.b64decode(o.data["image/png"]))
                    alt = re.findall(r'title="([^"]+)"', c.source)
                    body.append(f'<figure><img src="{img.name}" alt="{html.escape(". ".join(alt) or "figure")}" loading="lazy"></figure>')
                elif o.output_type == "error":
                    raise RuntimeError(f"{f.name}: {o.evalue}")
        if answer_open:
            body.append("</details>")
        link = lambda g, label: f'<a href="{g.stem}.html"><span>{label}</span>{html.escape(titles[g.stem])}</a>' if g else "<i></i>"
        setup = nbformat.v4.new_code_cell(SETUP)
        setup["id"] = "setup"
        nb.cells.insert(1, setup)
        nbformat.write(nb, OUT_NB / f"{f.stem}.ipynb")
        page = PAGE.format(title=html.escape(titles[f.stem]), body="\n".join(body),
                           colab=f"https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{f.stem}.ipynb",
                           source=f"https://github.com/{REPO}/blob/main/tutorials/{f.name}",
                           prev=link(files[i - 1] if i else None, "Previous"),
                           next=link(files[i + 1] if i + 1 < len(files) else None, "Next"))
        (OUT_WEB / f"{f.stem}.html").write_text(page, encoding="utf-8")
        print("built", f.stem)


if __name__ == "__main__":
    main({int(a) for a in sys.argv[1:]})
