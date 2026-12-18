"""Convert a '# %%' percent-format script into a Jupyter notebook.  Usage: python py_to_ipynb.py in.py out.ipynb"""
import json, sys, re

src, dst = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()
cells, cur, kind = [], [], None

def flush():
    if kind is None:
        return
    lines = cur[:]
    while lines and not lines[-1].strip():
        lines.pop()
    if kind == "markdown":
        lines = [re.sub(r"^# ?", "", l) for l in lines]
    body = "\n".join(lines)
    cell = {"id": f"cell-{len(cells):03d}", "cell_type": kind, "metadata": {}, "source": body.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)

for line in text.splitlines():
    m = re.match(r"^# %%( \[markdown\])?\s*$", line)
    if m:
        flush()
        kind, cur = ("markdown" if m.group(1) else "code"), []
    elif kind is not None:
        cur.append(line)
flush()

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(dst, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"{len(cells)} cells -> {dst}")
