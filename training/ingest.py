"""Private Common Voice 28 haz ingestion. Never log signed URLs."""

import gzip, hashlib, re, shutil, tarfile, tempfile, time
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url, target, expected, attempts=5):
    expected = expected.lower().strip()
    if not re.fullmatch("[a-f0-9]{64}", expected):
        raise ValueError("Provide trusted SHA-256")
    if target.exists():
        if sha(target) != expected:
            raise ValueError("Existing archive checksum mismatch")
        return
    part = target.with_suffix(".part")
    for i in range(attempts):
        if part.exists() and sha(part) == expected:
            break
        start = part.stat().st_size if part.exists() else 0
        if not url.startswith("https://"):
            raise ValueError("Provide a fresh authorized HTTPS URL")
        try:
            headers = {"Accept-Encoding": "identity"}
            if start:
                headers["Range"] = f"bytes={start}-"
            with urlopen(Request(url, headers=headers), timeout=60) as r:
                if not r.geturl().startswith("https://"):
                    raise ValueError("Insecure redirect")
                if r.status == 206:
                    m = re.fullmatch(
                        r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", "")
                    )
                    if (
                        not m
                        or int(m[1]) != start
                        or not start <= int(m[2]) < int(m[3])
                    ):
                        raise ValueError("Invalid byte range")
                    total = int(m[3])
                elif r.status == 200:
                    start = 0
                    total = int(r.headers.get("Content-Length", 0))
                else:
                    raise ValueError("Unexpected HTTP status")
                with part.open("ab" if start else "wb") as f:
                    shutil.copyfileobj(r, f, 65536)
            if total and part.stat().st_size < total:
                continue
            if sha(part) == expected:
                break
            part.unlink()
            raise ValueError("Archive checksum mismatch. Check release and digest.")
        except HTTPError as e:
            if e.code == 416 and start:
                part.unlink()
                continue
            if e.code < 500 and e.code not in (408, 429):
                raise RuntimeError(f"HTTP {e.code}. Refresh private link.") from None
        except (OSError, HTTPException):
            pass
        time.sleep(2**i)
    if not part.exists() or sha(part) != expected:
        raise RuntimeError("Transfer incomplete. Rerun with a fresh URL to resume.")
    part.replace(target)


def unpack(archive, local):
    """Read through gzip footer and extract only regular split tables and clips."""
    local.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=local) as tmp:
        with gzip.open(archive) as stream, tarfile.open(fileobj=stream, mode="r|") as t:
            for m in t:
                p = Path(m.name)
                if p.is_absolute() or ".." in p.parts or not (m.isfile() or m.isdir()):
                    raise ValueError("Unsafe archive entry")
                if not m.isfile():
                    continue
                if not (
                    (
                        p.parent.name == "haz"
                        and p.name in {"train.tsv", "dev.tsv", "test.tsv"}
                    )
                    or (
                        p.parent.parent.name == "haz"
                        and p.parent.name == "clips"
                        and p.suffix == ".mp3"
                    )
                ):
                    continue
                dest = Path(tmp) / p
                dest.parent.mkdir(parents=True, exist_ok=True)
                with t.extractfile(m) as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out)
            while stream.read(1048576):
                pass
        roots = list(Path(tmp).rglob("haz/train.tsv"))
        if len(roots) != 1:
            raise ValueError("Expected one haz release")
        root = roots[0].parent
        if not all((root / name).exists() for name in ("dev.tsv", "test.tsv", "clips")):
            raise ValueError("Incomplete release")
        final = local / "haz"
        root.rename(final)
        return final
