"""check_files.py : every Python file parses, every JSON file loads, and every link in a Markdown file to another file or heading of this repo works."""
import ast, json, os, re, subprocess, sys
files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], capture_output=True, text=True, check=True).stdout.split("\n")[:-1]
bad = []

def text(f): return open(f, encoding="utf-8").read()

def anchors(f):
    """heading names the way GitHub writes them in links"""
    out, code = set(), False
    for l in text(f).splitlines():
        if l.startswith("```"): code = not code
        m = None if code else re.match(r"#{1,6} (.*)", l)
        if m:
            name = re.sub(r"[^\w\- ]", "", m[1].strip().lower()).replace(" ", "-"); n = 1; key = name
            while key in out: key = f"{name}-{n}"; n += 1
            out.add(key)
    return out

for f in filter(os.path.exists, files):
    try:
        if f.endswith(".py"): ast.parse(text(f), f)
        if f.endswith(".json"): json.loads(text(f))
    except ValueError as e: bad.append(f"{f}: {e}")
    except SyntaxError as e: bad.append(f"{f}: {e}")
    if f.endswith(".md"):
        body = re.sub(r"```.*?```", "", text(f), flags=re.S)
        for link in re.findall(r"\]\(([^)\s]+)\)", body) + re.findall(r'(?:src|srcset|href)="([^"]+)"', body):
            if re.match(r"[a-z]+:", link): continue
            path, _, name = link.partition("#"); target = os.path.normpath(os.path.join(os.path.dirname(f), path)) if path else f
            if not os.path.exists(target): bad.append(f"{f}: {link} does not exist")
            elif name and name not in anchors(target): bad.append(f"{f}: {link}: no such heading")
print("\n".join(bad) or f"{len(files)} files are fine"); sys.exit(bool(bad))
