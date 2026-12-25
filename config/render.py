"""Render the two local configs together, using the pinned runtime's PyYAML."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp

import yaml

CONFIG = Path(__file__).resolve().parent
ROOT = CONFIG.parent


def profiles(names):
    client = json.loads((CONFIG / "opencode.json").read_text())
    router = yaml.safe_load((CONFIG / "models.yaml").read_text())
    provider = client["providers"]["local"]
    catalog = provider["models"]
    if router["models"].keys() != catalog.keys():
        raise SystemExit("OpenCode and router catalogs differ.")
    if not names or not names <= catalog.keys():
        raise SystemExit("Select installed profiles from the catalog with restore.py --model.")
    for obj in (provider, router):
        obj["models"] = {k: v for k, v in obj["models"].items() if k in names}
    if client["model"] not in {f"local/{name}" for name in names}:
        client["model"] = "local/" + next(iter(provider["models"]))
    # OpenCode loads a directory, not a file. Allow only this entry point
    # after the wildcard deny; another package or server file could take precedence.
    hook = CONFIG / "tool-text"
    script = hook / "index.js"
    if (any(c in str(hook) for c in "*?") or script.resolve() != script or not script.is_file()
            or any(p.name not in {"index.js", ".DS_Store"} for p in hook.iterdir())):
        raise SystemExit("Expected only config/tool-text/index.js in a real directory without * or ? in its path.")
    client["plugins"].append(str(hook))
    client["policies"].append(dict(action="plugin.use", resource=str(hook), effect="allow"))
    return {
        "opencode.json": json.dumps(client, ensure_ascii=False, indent=2) + "\n",
        "models.yaml": yaml.safe_dump(router, sort_keys=False, width=120),
    }


def render(mode, names):
    files = profiles(names)
    changed = [k for k, text in files.items() if not (ROOT / k).is_file() or (ROOT / k).read_text() != text]
    if mode != "install":
        if changed:
            raise SystemExit(f"Missing or outdated {', '.join(changed)}. Run restore.py --model with the desired IDs.")
        return
    with TemporaryDirectory(dir=ROOT / ".local") as tmp:
        for name, text in files.items():
            (Path(tmp) / name).write_text(text)
        subprocess.run(
            [ROOT / ".local/tools/swap/llama-swap", "-config", Path(tmp) / "models.yaml", "-validate"],
            cwd=ROOT, check=True,
        )
        existing = [name for name in changed if (ROOT / name).is_file()]
        if existing:
            backup = Path(mkdtemp(prefix="previous-config-", dir=ROOT / ".local"))
            for name in existing:
                shutil.copy2(ROOT / name, backup / name)
            print("Previous configuration saved in", backup)
        for name in changed:
            (Path(tmp) / name).replace(ROOT / name)


if __name__ == "__main__":
    render(sys.argv[1], set(sys.argv[2:]))
