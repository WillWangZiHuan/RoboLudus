"""CPU checks for the public clone, before downloading GPU dependencies."""
import hashlib
import json
from pathlib import Path
import subprocess

from robotower.cli import runtime_lock


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "foundation/RoboDojo"


def test_public_runtime_snapshot():
    manifest = json.loads((ROOT / "configs/foundation-lock.json").read_text())
    lock = runtime_lock()
    repos = {r["destination"]: r for r in manifest["repositories"]}
    bundled = repos["foundation/RoboDojo"]
    assert bundled["commit"] == lock["robodojo"]["commit"]
    assert not (RUNTIME / ".git").exists()
    assert not (RUNTIME / ".gitmodules").exists()
    files = [f for f in manifest["files"] if f["path"].startswith("foundation/RoboDojo/")
             and "/third_party/" not in f["path"]]
    assert len(files) == bundled["file_count"] > 0
    for entry in files:
        path = ROOT / entry["path"]
        assert path.relative_to(RUNTIME).parts[0] in lock["robodojo"]["git_objects"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], path
    for relative, commit in lock["submodules"].items():
        assert repos["foundation/RoboDojo/" + relative]["commit"] == commit


def test_public_dependencies_are_pinned():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    expected = runtime_lock()["submodules"]
    modules = git("config", "-f", ".gitmodules", "--get-regexp", r"^submodule\..*\.path$")
    paths = {}
    for line in modules.splitlines():
        key, path = line.split(maxsplit=1)
        url = git("config", "-f", ".gitmodules", "--get", key.removesuffix("path") + "url")
        assert url.startswith("https://github.com/yuechen0614/")
        mode, commit, _ = git("ls-files", "--stage", "--", path).split(maxsplit=2)
        assert mode == "160000"
        paths[Path(path).relative_to("foundation/RoboDojo").as_posix()] = commit
    assert paths == expected
    assets = json.loads((ROOT / "configs/assets.json").read_text())
    assert assets["revision"] == runtime_lock()["assets"]["revision"]
    for asset in assets["files"]:
        assert asset["url"] == (f"https://huggingface.co/datasets/{assets['dataset']}/resolve/"
                                f"{assets['revision']}/{asset['dataset_path']}")


def test_preflight_requires_only_distributed_assets(tmp_path):
    from robotower.cli import inspect_runtime

    paths = [e["path"] for e in json.loads((ROOT / "configs/assets.json").read_text())["files"]]
    checks = inspect_runtime(tmp_path)["checks"]
    required = [c["check"] for c in checks if c["check"].startswith("Assets/")]
    assert required
    for entry in required:
        prefix = "foundation/RoboDojo/" + entry
        assert any(p == prefix or p.startswith(prefix + "/") for p in paths), entry
