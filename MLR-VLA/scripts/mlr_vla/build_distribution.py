"""Build and verify the two MLR-VLA distributions from the local source checkout."""

import argparse
import ast
import hashlib
import io
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
PATCH = "patches/mlr_vla.patch"
DOCS = ("MLR_VLA_METHOD.md", "TRAINING_GUIDE.md", "DEPLOYMENT_GUIDE.md", "SERVER_MIGRATION.md")
UPSTREAM_CHANGES = (
    "scripts/train.py", "src/openpi/models/model.py", "src/openpi/models/pi0.py",
    "src/openpi/models/pi0_config.py", "src/openpi/training/config.py", "src/openpi/training/data_loader.py",
)


def git(*args, cwd=ROOT):
    return subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=cwd, capture_output=True, check=True).stdout


def project_text_files():
    files = {
        "README_MLR_VLA.md", "CHANGELOG_MLR_VLA.md", "src/openpi/models/light_aug.py",
        "src/openpi/training/mlr_vla.py", *(f"docs/{name}" for name in DOCS),
    }
    for directory in ("scripts/mlr_vla", "tests/mlr_vla", "configs/mlr_vla"):
        files.update(
            path.relative_to(ROOT).as_posix() for path in (ROOT / directory).iterdir()
            if path.is_file() and path.suffix in (".py", ".sh", ".yaml", ".json", ".example")
        )
    return files


def archive(path, prefix, names):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as package:
        for name in sorted(names):
            package.write(ROOT / name, f"{prefix}/{name}")
    with zipfile.ZipFile(path) as package:
        if package.testzip() is not None:
            raise RuntimeError(f"Archive CRC failure in {path}")
        if set(package.namelist()) != {f"{prefix}/{name}" for name in names}:
            raise RuntimeError(f"Archive inclusion mismatch in {path}")
        for item in package.namelist():
            parts = PurePosixPath(item).parts
            if any(part in (".git", ".venv", "__pycache__") for part in parts) or item.endswith(".pem"):
                raise RuntimeError(f"Unexpected archive input {item}")
    print(f"{path} | {len(names)} files | SHA256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


def verify_roundtrip(full, migration, text):
    parent = ROOT.parent.resolve()
    with tempfile.TemporaryDirectory(prefix=".verify-mlr-", dir=parent) as directory:
        tmp = Path(directory).resolve()
        if not tmp.is_relative_to(parent):
            raise RuntimeError("Verification directory escaped the workspace")
        with zipfile.ZipFile(full) as package:
            package.extractall(tmp)
        local = tmp / "openpi-mlr-vla"
        subprocess.run(
            [sys.executable, "-m", "compileall", "-q", str(local / "scripts" / "mlr_vla")], check=True,
        )
        with zipfile.ZipFile(migration) as package:
            package.extractall(tmp)
        # Use the pristine imported upstream tree from the Git baseline, then test application.
        upstream = tmp / "upstream"
        upstream.mkdir()
        tree = git("archive", "--format=tar", "HEAD")
        with tarfile.open(fileobj=io.BytesIO(tree)) as pristine:
            pristine.extractall(upstream, filter="data")
        migrated = tmp / "openpi-mlr-vla-patch" / PATCH
        git("apply", "--check", str(migrated), cwd=upstream)
        git("apply", str(migrated), cwd=upstream)
        for name in (*UPSTREAM_CHANGES, *text):
            if (upstream / name).read_bytes() != (ROOT / name).read_bytes():
                raise RuntimeError(f"Applied patch differs from delivered workspace file: {name}")
    print("Both ZIPs extracted, and the migration patch applied byte-for-byte to the pristine source tree.")


def verify_model_invariants():
    path = "src/openpi/models/pi0.py"
    before = ast.parse(git("show", f"HEAD:{path}"))
    after = ast.parse((ROOT / path).read_bytes())

    def method(tree, name):
        model = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Pi0")
        return next(node for node in model.body if isinstance(node, ast.FunctionDef) and node.name == name)

    old_loss, new_loss = method(before, "compute_loss"), method(after, "compute_loss")
    for node in ast.walk(new_loss):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "preprocess_observation":
            node.keywords = [kw for kw in node.keywords if kw.arg != "lighting_aug"]
    if ast.dump(old_loss) != ast.dump(new_loss):
        raise RuntimeError("Unexpected semantic change to the original Flow Matching compute_loss method")
    if ast.dump(method(before, "sample_actions")) != ast.dump(method(after, "sample_actions")):
        raise RuntimeError("Unexpected change to original sample_actions")
    old_init, new_init = method(before, "__init__"), method(after, "__init__")
    new_init.body = [
        statement for statement in new_init.body if not (
            isinstance(statement, ast.Assign) and len(statement.targets) == 1
            and ast.unparse(statement.targets[0]) == "self.lighting_aug"
            and ast.unparse(statement.value) == "config.lighting_aug"
        )
    ]
    if ast.dump(old_init) != ast.dump(new_init):
        raise RuntimeError("Unexpected change to the original Pi0 module initialization")
    if git("diff", "HEAD", "--", "uv.lock", "pyproject.toml"):
        raise RuntimeError("Upstream dependency files changed")
    return (
        "PASS: compute_loss AST differs only by lighting_aug at preprocessing.\n"
        "PASS: sample_actions AST is identical to the source import.\n"
        "PASS: Pi0 initialization AST differs only by assigning the static lighting config.\n"
        "PASS: uv.lock and pyproject.toml are identical to the source import.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    report = ROOT / "outputs" / "test_reports" / "upstream_invariants.txt"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(verify_model_invariants(), encoding="utf-8")
    texts = project_text_files()
    git("add", "-N", "--", *sorted(texts))
    diff = git("diff", "--binary", "--no-ext-diff", "HEAD", "--", *UPSTREAM_CHANGES, *sorted(texts))
    if not diff or b"diff --git" not in diff:
        raise RuntimeError("Empty MLR-VLA patch")
    (ROOT / PATCH).parent.mkdir(exist_ok=True)
    (ROOT / PATCH).write_bytes(diff)
    (ROOT / "patches" / "changed_files.txt").write_bytes(
        git("diff", "--name-status", "HEAD", "--", *UPSTREAM_CHANGES, *sorted(texts))
    )
    sources = set(filter(None, git("ls-tree", "-r", "-z", "--name-only", "HEAD").decode("utf-8").split("\0")))
    artifacts = {
        file.relative_to(ROOT).as_posix() for folder in ("augmentation_samples", "figures", "test_reports")
        for file in (ROOT / "outputs" / folder).glob("*")
        if file.is_file() and file.suffix in (".png", ".json", ".svg", ".txt")
    }
    shared = texts | {PATCH, "patches/changed_files.txt", "FINAL_STATUS.md"}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    full, migration = (output / f"openpi-mlr-vla-{kind}.zip" for kind in ("full", "patch"))
    archive(full, "openpi-mlr-vla", sources | shared | artifacts)
    archive(migration, "openpi-mlr-vla-patch", shared)
    verify_roundtrip(full, migration, texts)


if __name__ == "__main__":
    main()
