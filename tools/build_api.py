"""Write docs/api.html, the reference for every public function, from the docstrings. Run:  python tools/build_api.py"""
import html
import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import delab  # noqa: E402

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>delab API reference</title>
<link rel="stylesheet" href="css/site.css">
</head>
<body class="tutorial api">
<header class="top"><a class="home" href="index.html">Detection &amp; Estimation Lab</a>
<nav><a href="index.html#demos">Demos</a><a href="index.html#tutorials">Tutorials</a><a href="api.html">API</a></nav></header>
<main>
<h1>API reference</h1>
<p>Version {version}. Generated from the docstrings, so <code>help(delab.kalman.kf)</code> in Python shows the same text.</p>
<p class="links">{toc}</p>
{body}
</main>
</body>
</html>
"""


def members(mod):
    """Public functions and classes defined in ``mod``, in source order."""
    out = [(n, o) for n, o in vars(mod).items()
           if not n.startswith("_") and (inspect.isfunction(o) or inspect.isclass(o)) and o.__module__ == mod.__name__]
    return sorted(out, key=lambda p: inspect.getsourcelines(p[1])[1])


def markup(doc):
    """Escape a docstring and turn its backtick markup into code spans."""
    doc = re.sub(r":\w+:`([^`]+)`", r"`\1`", html.escape(doc))
    return re.sub(r"``?([^`\n]+)``?", r"<code>\1</code>", doc)


def entry(mod, name, obj):
    try:
        sig = str(inspect.signature(obj))
    except (TypeError, ValueError):
        sig = "(...)"
    doc = inspect.getdoc(obj) or ""
    if inspect.isclass(obj):
        for n, m in vars(obj).items():
            if not n.startswith("_") and (inspect.isfunction(m) or isinstance(m, property)):
                d = inspect.getdoc(m)
                if d:
                    doc += f"\n\n.{n}: {d}"
    anchor = f"{mod}.{name}"
    return (f'<h3 id="{anchor}"><code>{mod}.{name}</code><span class="sig">{html.escape(sig)}</span></h3>\n'
            f'<pre class="doc">{markup(doc)}</pre>')


def main():
    mods = delab.__all__ + ["plotstyle"]
    body, toc = [], []
    for m in mods:
        mod = getattr(delab, m, None) or __import__(f"delab.{m}", fromlist=[m])
        toc.append(f'<a href="#{m}">{m}</a>')
        body.append(f'<h2 id="{m}">{m}</h2>\n<p>{markup((inspect.getdoc(mod) or "").split(chr(10) * 2)[0])}</p>')
        body += [entry(m, n, o) for n, o in members(mod)]
    (ROOT / "docs" / "api.html").write_text(PAGE.format(version=delab.__version__, toc="".join(toc), body="\n".join(body)), encoding="utf-8")
    print("wrote docs/api.html:", sum(b.startswith("<h3") for b in body), "entries")


if __name__ == "__main__":
    main()
