"""Check the export without scanning ignored build products or Git internals."""
import hashlib
import ipaddress
import json
from pathlib import Path
import re
import zlib


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "runs/paper1_release"
ALLOWED = {".py", ".md", ".txt", ".json", ".csv", ".tex", ".pdf", ".png", ".cff"}
CONTROL = {"LICENSE", ".gitignore", ".gitattributes"}
RULES = {
    "local path": rb"(?i)(?<![a-z])[a-z]:[\\/]|/(?:home|Users)/[^/\s]+",
    "credential": rb"(?i)(?:gh[pousr]_|github_pat_|sk-|AIza|AKIA|ASIA|xox[baprs]-)[a-z0-9_-]{12,}|"
                  rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|Bearer\s+[a-z0-9_.-]{12,}|"
                  rb"(?:api[_-]?key|password|access[_-]?token|client[_-]?secret)\s*['\"]?\s*[:=]\s*['\"]?[^\s,'\"]{8,}",
    "user info": rb"https?://[^/\s]+:[^/\s]+@",
}
IP = re.compile(rb"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])|"
                rb"(?<![\w:])(?=[a-fA-F0-9:]*[a-fA-F0-9])(?:[a-fA-F0-9]{0,4}:){2,7}[a-fA-F0-9]{0,4}(?![\w:])")


def scan(name, content):
    for rule, pattern in RULES.items():
        if re.search(pattern, content):
            raise ValueError(f"{name}: {rule}")
    for match in IP.finditer(content):
        try:
            ipaddress.ip_address(match.group().decode("ascii"))
        except ValueError:
            continue
        raise ValueError(f"{name}: IP address")


def inspect_file(path):
    name = path.relative_to(ROOT).as_posix()
    if path.is_symlink() or path.stat().st_size > 10_000_000:
        raise ValueError(f"{name}: symlink or file over 10 MB")
    if path.suffix not in ALLOWED and name not in CONTROL:
        raise ValueError(f"{name}: file type not allowed")
    data = path.read_bytes()
    if path.suffix == ".png":
        from PIL import Image
        with Image.open(path) as image:
            scan(name, repr(image.info).encode())
            image.verify()
    elif path.suffix == ".pdf":
        scan(name, data)
        for block in re.findall(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
            try:
                decoded = zlib.decompress(block)
            except zlib.error:
                continue
            scan(name, decoded)
    else:
        data.decode("utf-8")
        scan(name, data)
    return hashlib.sha256(data).hexdigest()


def main():
    hashes = {}
    for path in sorted(ROOT.rglob("*")):
        name = path.relative_to(ROOT)
        if name.parts[0] in {".git", "build", ".venv"} or "__pycache__" in name.parts:
            continue
        if path.is_file() or path.is_symlink():
            hashes[name.as_posix()] = inspect_file(path)
    manifest = json.loads((ARCHIVE / "MANIFEST_SHA256.json").read_bytes())
    for name, digest in manifest["outputs"].items():
        if hashes["runs/paper1_release/" + name] != digest:
            raise ValueError(f"Archive hash mismatch: {name}")
    print(f"Checked {len(hashes)} files and {len(manifest['outputs'])} archive hashes.")


if __name__ == "__main__":
    main()
