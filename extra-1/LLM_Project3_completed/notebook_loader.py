import json
from pathlib import Path


def load_notebook_defs(path, stop_at=None, skip_if_contains=(), replacements=None, namespace=None):
    notebook = json.loads(Path(path).read_text(encoding="utf-8"))
    ns = {"__name__": "notebook_module"} if namespace is None else namespace
    for index, cell in enumerate(notebook["cells"]):
        source = "".join(cell["source"])
        if stop_at and stop_at in source:
            break
        if cell["cell_type"] != "code":
            continue
        if any(marker in source for marker in skip_if_contains):
            continue
        for old, new in (replacements or {}).items():
            source = source.replace(old, new)
        lines = [line for line in source.splitlines() if not line.lstrip().startswith(("%", "!"))]
        exec(compile("\n".join(lines), f"{Path(path).name}[cell {index}]", "exec"), ns)
    return ns
