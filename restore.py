"""List profiles offline. Install on request with --model, --all, --vision or --cua."""

from argparse import ArgumentParser, BooleanOptionalAction
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".local"
PYTHON = "3.12.16"
MLX_LM = "0.32.2+gbd0c171d51c"
ALTERNATIVES = {"inkling": "inkling-q4", "inkling-u2": "inkling-u3"}


def verify(path, expected, check):
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f"Missing or empty: {path}")
    if check == "quick" and path.suffix != ".py":
        return
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise SystemExit(f"Checksum mismatch: {path}. Refusing to overwrite it.")


def fetch(path, url, digest, check):
    if check or path.exists():
        return verify(path, digest, check)
    print("Downloading", path.name, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        new = Path(tmp) / path.name
        subprocess.run(
            [
                "/usr/bin/curl",
                "-qfsSL",
                "--retry",
                "3",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--connect-timeout",
                "20",
                "--speed-limit",
                "1024",
                "--speed-time",
                "90",
                "-o",
                new,
                url,
            ],
            check=True,
        )
        verify(new, digest, check)
        os.link(new, path)


def binary(asset, check):
    directory = LOCAL / "tools" / asset["destination"]

    def validate(folder):
        for name, digest in asset["files"].items():
            verify(folder / name, digest, check)
        if "exe" in asset and not os.access(folder / asset["exe"], os.X_OK):
            raise SystemExit(f"Not executable: {folder / asset['exe']}")

    if not check and not directory.exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory.parent) as tmp:
            archive = Path(tmp) / "runtime"
            fetch(archive, asset["url"], asset["sha256"], False)
            extracted = Path(tmp) / "out"
            extracted.mkdir()
            # macOS bsdtar handles both tarballs and the pinned Fermion wheel.
            flags = ["--strip-components", str(asset["strip"])] if asset.get("strip") else []
            subprocess.run(["/usr/bin/tar", "-xf", archive, "-C", extracted, *flags], check=True)
            validate(extracted)
            extracted.rename(directory)
    else:
        try:
            validate(directory)
        except SystemExit as error:
            raise SystemExit(f"{error}\nMove the entire {directory} folder aside before restoring.") from None


def puli_layout(directory, layout, check):
    target = LOCAL / "profiles" / f"{directory.name}-metal.u32"
    for module in ("engine.py", "server.py"):
        if not (ROOT / "puli" / module).is_file():
            raise SystemExit(f"Missing local Puli runner: puli/{module}")
    if not check and not target.exists():
        print("Preparing Puli's file-backed Metal layout", flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            packed = Path(tmp) / target.name
            subprocess.run(
                [LOCAL / "mlx-runtime/bin/python", "-I", "-B", ROOT / "puli/pack.py", directory, packed],
                check=True,
            )
            verify(packed, layout["sha256"], False)
            os.link(packed, target)
    else:
        verify(target, layout["sha256"], check)
    if target.stat().st_size != layout["size"]:
        raise SystemExit(f"Incomplete Puli layout: {target}")


def model_path(model):
    return LOCAL / "models" / model.get("directory", model["id"].split("/")[-1])


def shared_weights(models, selected):
    """Reuse matching shards even when profiles are installed on different days."""
    missing = {
        model["files"][name]
        for key, model in models.items() if key in selected
        for name in model["weights"] if not (model_path(model) / name).exists()
    }
    sources = {}
    for model in models.values():
        for name in model["weights"]:
            digest = model["files"][name]
            path = model_path(model) / name
            if digest in missing and path.is_file():
                verify(path, digest, "full")
                sources[digest] = path
                missing.remove(digest)
    return sources


def checkpoint(model, context, check, verified):
    directory = model_path(model)
    revision = model["revision"]
    for name, digest in model["files"].items():
        path = directory / name
        # Qwen4's second shard is identical across quants. Keep the two filenames
        # expected by the engine without storing or transferring 11.52 GB twice.
        source = verified.get(digest)
        if source is not None:
            if path.exists() and path.samefile(source):
                continue
            if not check and not path.exists() and name in model["weights"]:
                path.parent.mkdir(parents=True, exist_ok=True)
                os.link(source, path)
                continue
        fetch(path, f"https://huggingface.co/{model['id']}/resolve/{revision}/{name}", digest, check)
        verified[digest] = path
    for name, size in model["weights"].items():
        if (directory / name).stat().st_size != size:
            raise SystemExit(f"Incomplete weights: {directory / name}")
    if "metal_layout" in model:
        puli_layout(directory, model["metal_layout"], check)
        return
    if not model.get("context_profile"):
        return
    # Bound the server without changing the downloaded checkpoint or copying weights.
    config = json.loads((directory / "config.json").read_text())
    if context > config.get("text_config", config)["max_position_embeddings"]:
        raise SystemExit("Context limit exceeds checkpoint capacity.")
    config["max_position_embeddings"] = context
    profile = LOCAL / "profiles" / f"{directory.name}-{context}"
    path = profile / "config.json"
    if not check:
        profile.mkdir(exist_ok=True, parents=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(config, f, indent=2)
    if not path.is_file() or json.loads(path.read_text()) != config:
        raise SystemExit(f"Profile mismatch: {path}")
    for name in model["files"].keys() - {"config.json"}:
        link = profile / name
        if not check and not link.exists():
            link.symlink_to(os.path.relpath(directory / name, profile))
        if not link.is_symlink() or link.resolve() != (directory / name).resolve():
            raise SystemExit(f"Wrong link: {link}")


def enable(active, selected):
    """Changing precision replaces the matching picker entry, not its files."""
    enabled = active | selected
    for compact, standard in ALTERNATIVES.items():
        if {compact, standard} <= selected:
            raise SystemExit(f"Choose one of {standard} or {compact}, not both.")
        if {compact, standard} <= enabled:
            enabled.remove(standard if compact in selected else compact)
    return enabled


def apple_vision():
    """Optional on-device image descriptions. Light works without Apple Intelligence."""
    if int(platform.mac_ver()[0].split(".")[0]) < 27:
        return
    target = LOCAL / "tools/AppleVision"
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        binary = Path(tmp) / target.name
        result = subprocess.run(["/usr/bin/xcrun", "swiftc", "-parse-as-library", ROOT / "bench/AppleVision.swift",
                                 "-o", binary], stderr=subprocess.PIPE)
        if not result.returncode:
            binary.replace(target)
        else:
            print("Apple image reader needs the macOS 27 SDK; Light remains available.")


def main(check, requested, everything, vision=False, cua=None):
    lock = json.loads((ROOT / "runtime.lock.json").read_text())
    models = lock["models"]
    catalog = json.loads((ROOT / "config/opencode.json").read_text())["providers"]["local"]["models"]
    if catalog.keys() != models.keys():
        raise SystemExit("Model names differ between OpenCode and the lock.")
    if {m["draft"] for m in models.values() if "draft" in m} != lock["drafts"].keys():
        raise SystemExit("Missing or unused draft in the runtime lock.")
    current = ROOT / "opencode.json"
    previous = json.loads(current.read_text()) if current.exists() else {}
    installed = previous.get("providers", {}).get("local", {}).get("models", {})
    active = set(installed)
    if not check and not requested and not everything and not vision and cua is None:
        for key, item in catalog.items():
            model = models[key]
            size = sum(model["weights"].values())
            if "draft" in model:
                size += sum(lock["drafts"][model["draft"]]["weights"].values())
            size += model.get("metal_layout", {}).get("size", 0)
            state = "enabled" if key in active else "alt" if key in ALTERNATIVES else "-"
            print(f"{key:14} {size / 1e9:5.1f} GB  {state:7}  {item['name']}")
        print("Per-profile sizes exclude engines. Shared files count once on disk.")
        print("alt = optional smaller replacement, not included in --all.")
        print("Install: python3 restore.py --model inkling-q4 puli   |   Verify: python3 restore.py --check")
        return
    selected = models.keys() - ALTERNATIVES.keys() if everything else set(requested or (active if check else ()))
    if cua is None:
        cua = "cua" in previous.get("mcp", {}).get("servers", {})
    if cua and not os.access("/Applications/CuaDriver.app/Contents/MacOS/cua-driver", os.X_OK):
        raise SystemExit("Install Cua Driver in /Applications first, or use --no-cua. See README.md.")
    vision = vision or cua or any("image" in m["capabilities"]["input"] for m in installed.values())
    if vision:
        if not all((ROOT / "bench" / name).is_file() for name in ("gateway.py", "attachments.py", "vision.py")):
            raise SystemExit("Missing local media adapter. See README.md.")
        selected.add("code")
    unknown = (active | selected) - models.keys()
    if unknown:
        raise SystemExit("Unknown model: " + ", ".join(sorted(unknown)) + ". Run python3 restore.py to list IDs.")
    if not selected or (check and not selected <= active):
        raise SystemExit("No matching install. Choose profiles with python3 restore.py --model ID [ID ...].")
    enabled = active if check else enable(active, selected)
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise SystemExit("This configuration is for Apple silicon Macs.")
    if check != "quick" and not shutil.which("uv"):
        raise SystemExit("Install uv first (brew install uv).")
    os.umask(0o077)
    if not (ROOT / "metal.py").is_file():
        raise SystemExit("Missing local Apple silicon launcher: metal.py")
    python_runtime(check)
    if vision:
        python_runtime(check, vision=True)
    for asset in lock["assets"]:
        if "profiles" not in asset or selected.intersection(asset["profiles"]):
            binary(asset, check)
    verified = {} if check else shared_weights(models, selected)
    if vision:
        for key in sorted((selected if check else enabled) & lock["projectors"].keys()):
            checkpoint(lock["projectors"][key], None, check, verified)
        if not check:
            apple_vision()
    drafts = {models[k].get("draft") for k in selected}
    for key, draft in lock["drafts"].items():
        if key in drafts:
            checkpoint(draft, None, check, verified)
    for key in sorted(selected):
        model = models[key]
        checkpoint(model, catalog[key]["limit"]["context"], check, verified)
        if check != "quick":
            print(key, "verified")
    subprocess.run(
        [LOCAL / "mlx-runtime/bin/python", "-I", "-B", ROOT / "config/render.py", check or "install",
         *(["--vision"] if vision else []), *(["--cua"] if cua else []), *sorted(enabled)],
        check=True,
    )
    if check == "full":
        subprocess.run(
            [LOCAL / "tools/swap/llama-swap", "-config", ROOT / "models.yaml", "-validate"],
            cwd=ROOT,
            check=True,
        )
    print("Enabled:", ", ".join(sorted(enabled)), "| vision:", vision, "| Cua:", cua)


def python_runtime(check, vision=False):
    venv = LOCAL / ("vision-runtime" if vision else "mlx-runtime")
    requirements = ROOT / ("bench/vision-requirements.txt" if vision else "requirements.txt")
    py = venv / "bin/python"
    if not check:
        env = dict(
            os.environ,
            UV_PYTHON_INSTALL_DIR=str(LOCAL / "python"),
            SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MLX_LM=MLX_LM,
        )
        if not vision:
            subprocess.run(["uv", "python", "install", "--no-bin", "--no-registry", PYTHON], env=env, check=True)
        if not venv.exists():
            subprocess.run(["uv", "venv", "--managed-python", "--python", PYTHON, venv], env=env, check=True)
    if not os.access(py, os.X_OK):
        raise SystemExit(f"Missing: {py}. See the restore steps in README.md.")
    version = subprocess.check_output(
        [py, "-I", "-S", "-c", "import platform;print(platform.python_version())"], text=True
    ).strip()
    if version != PYTHON or (LOCAL / "python").resolve() not in py.resolve().parents:
        raise SystemExit(f"Wrong Python environment: {venv}. See README.md.")
    if not check:
        subprocess.run(["uv", "pip", "sync", "--compile-bytecode", "--python", py, requirements], env=env, check=True)
    packages = venv / "lib/python3.12/site-packages"
    required = ["mlx_vlm/__init__.py"] if vision else ["mlx_lm/server_v2/__main__.py", "pypdfium2/__init__.py"]
    if not all((packages / name).is_file() for name in required):
        raise SystemExit(f"Incomplete runtime: {venv}. Run python3 restore.py --model ID.")
    if check != "quick":
        subprocess.run(["uv", "pip", "check", "--offline", "--python", py], check=True)
        versions = json.loads(
            subprocess.check_output(["uv", "pip", "list", "--offline", "--format", "json", "--python", py])
        )
        installed = {p["name"]: p["version"] for p in versions}
        spec = requirements.read_text().splitlines()
        pinned = dict(line.split("==", 1) for line in spec if "==" in line)
        if not vision:
            pinned["mlx-lm"] = MLX_LM
        if installed != pinned:
            raise SystemExit(f"Python packages differ from {requirements.name}. Run python3 restore.py --model ID.")
        if vision:
            return
        origin = json.loads(
            subprocess.check_output(
                [
                    py,
                    "-I",
                    "-c",
                    "import importlib.metadata as m;print(m.distribution('mlx-lm').read_text('direct_url.json'))",
                ]
            )
        )
        if not any(line.startswith("mlx-lm[server] @ " + origin["url"] + "#sha256=") for line in spec):
            raise SystemExit("MLX-LM source differs from requirements.txt.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_const", const="full", help="Check local files only; no downloads"
    )
    mode.add_argument(
        "--quick", dest="check", action="store_const", const="quick", help="Check required paths for startup"
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--model", nargs="+", metavar="ID", help="Choose one or more profiles by ID")
    scope.add_argument("--all", action="store_true", help="Select all standard profiles, not alternatives")
    parser.add_argument("--vision", action="store_true", help="Add native image encoders, local image descriptions and PDF support")
    parser.add_argument("--cua", action=BooleanOptionalAction, help="Enable the project Cua tool (implies --vision), or disable just the tool")
    args = parser.parse_args()
    main(args.check, args.model, args.all, args.vision, args.cua)
