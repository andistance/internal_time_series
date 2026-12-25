"""Check README 1.7.5 source inventory without loading training dependencies."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(root, manifest, paths_only=False):
    root = Path(root).resolve()
    missing, changed = [], []
    for row in manifest["files"]:
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Inventory paths must stay inside the repository")
        if not path.is_file():
            missing.append(row["path"])
        elif not paths_only:
            content = path.read_bytes().replace(b"\r\n", b"\n")
            if hashlib.sha256(content).hexdigest() != row["sha256_lf"]:
                changed.append(row["path"])
    return missing, changed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "scripts/pure_loss_required_files.json")
    parser.add_argument("--paths_only", "--paths-only", action="store_true",
                        help="Check file presence only, e.g. after intentionally editing GPU settings")
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf8"))
    missing, changed = verify(ROOT, manifest, args.paths_only)
    for path in missing:
        print("缺失文件：" + path)
    for path in changed:
        print("版本不匹配：" + path)
    print(f"已核对 {len(manifest['files'])} 份源码与依赖；缺失 {len(missing)}，版本不匹配 {len(changed)}。")
    return 1 if missing or changed else 0


if __name__ == "__main__":
    raise SystemExit(main())
