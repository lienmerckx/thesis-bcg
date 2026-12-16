"""Compare every function in the .py files with the same function in a notebook (.ipynb), without running anything.
Usage:  python scripts/check_against_notebook.py notebooks/HRRR_midterm.ipynb
'same' = identical code (comments and blank lines ignored)."""
import ast, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]                      # the thesis-bcg folder
notebook = Path(sys.argv[1]) if len(sys.argv) > 1 else sys.exit("Give the path of the notebook, e.g. notebooks/HRRR_midterm.ipynb")

def functions(source):
    """{name: normalised code} of the top-level functions in a piece of Python."""
    lines = ["# " + l if l.lstrip().startswith(("!", "%")) else l for l in source.splitlines()]   # notebook magics
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError:
        return {}
    return {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef)}

nb_funcs = {}
for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]:
    if cell["cell_type"] == "code":
        nb_funcs.update(functions("".join(cell["source"])))      # a later definition wins, as when the notebook runs

rows = []
for py in sorted(ROOT.glob("*.py")):
    for name, code in functions(py.read_text(encoding="utf-8")).items():
        if name not in nb_funcs:
            rows.append((py.name, name, "only in .py (new)"))
        else:
            rows.append((py.name, name, "same" if code == nb_funcs[name] else "DIFFERENT"))

width = max(len(f"{f}  {n}") for f, n, _ in rows) + 2
for f, n, r in sorted(rows, key=lambda r: (r[2] == "same", r[0], r[1])):
    print(f"{(f + '  ' + n):<{width}}{r}")
in_py = {n for _, n, _ in rows}
print(f"\n{sum(r == 'same' for *_, r in rows)} of {len(rows)} functions identical to the notebook.")
print("Functions only in the notebook (should be the report functions):", ", ".join(sorted(set(nb_funcs) - in_py)))
