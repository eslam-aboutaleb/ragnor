"""Test helper: make llama-index-core's bundled NLTK data loadable.

Recent NLTK refuses to read data from a directory that other accounts can write
to. CI runners install packages with a permissive umask, so the bundled
``_static/nltk_cache`` directory trips that check and ``SentenceSplitter``
fails with ``LookupError: Resource 'stopwords' not found``. Removing the
group/other write bits is exactly what NLTK's error message asks for. The
runner's package cache can also hardlink the data files, and the path-security
layer refuses multiply-linked files, so those are replaced by plain copies.
"""

from __future__ import annotations

import os
import stat
from contextlib import contextmanager
from pathlib import Path


def harden_nltk_cache() -> None:
    try:
        import llama_index.core  # noqa: PLC0415
    except ImportError:
        return
    cache = Path(llama_index.core.__file__).parent / "_static" / "nltk_cache"
    if not cache.exists():
        return
    # pytest-xdist workers harden the same site-packages cache concurrently;
    # serialize so no worker scans the directory mid-mutation.
    with _cache_lock(cache):
        for root, _dirs, files in os.walk(cache):
            for name in files:
                _unlink_shared(Path(root) / name)
        for root, dirs, files in os.walk(cache):
            for name in [root, *[os.path.join(root, n) for n in dirs + files]]:
                mode = os.stat(name).st_mode
                if mode & (stat.S_IWGRP | stat.S_IWOTH):
                    os.chmod(name, mode & ~(stat.S_IWGRP | stat.S_IWOTH))


@contextmanager
def _cache_lock(cache: Path):
    """Best-effort exclusive lock around cache hardening (no-op off-POSIX)."""
    try:
        import fcntl  # noqa: PLC0415
    except ImportError:  # pragma: no cover - non-POSIX
        yield
        return
    lock_path = cache.parent / ".nltk_cache_harden.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _unlink_shared(path: Path) -> None:
    """Replace a hardlinked file with an independent copy of the same bytes.

    The swap goes through a same-directory temporary file and ``os.replace``
    so the target path never disappears. Parallel pytest-xdist workers run
    this helper on the same cache at the same time; an unlink-then-write gap
    made concurrent readers fail with ``FileNotFoundError``.
    """
    if path.is_symlink() or os.stat(path).st_nlink <= 1:
        return
    data = path.read_bytes()
    mode = stat.S_IMODE(os.stat(path).st_mode)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        tmp.chmod(mode)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
