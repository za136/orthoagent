"""Read single files out of a huge zip on a web server, without downloading the zip (T-080).

A zip has its table of contents at the end, so two or three HTTP range requests are enough to
find and read one member. Ava-256's zips are several TB together; we need 170 MB of them.
"""

from __future__ import annotations

import io
import time
import zipfile

import requests


class HttpFile(io.RawIOBase):
    """A read-only, seekable file on a server that answers range requests."""

    def __init__(self, url: str, block: int = 1 << 19) -> None:
        self.http, self.block, self.pos = requests.Session(), block, 0
        self.blocks: dict[int, bytes] = {}
        head = self.http.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        head.raise_for_status()
        if head.status_code != 206:
            raise OSError(f"no range requests on {url}")
        self.url, self.size = head.url, int(head.headers["Content-Range"].split("/")[1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def _fetch(self, start: int, stop: int) -> bytes:
        for attempt in range(6):
            try:
                span = {"Range": f"bytes={start}-{stop - 1}"}
                r = self.http.get(self.url, headers=span, timeout=120)
                if r.status_code == 206 and len(r.content) == stop - start:
                    return r.content
            except requests.RequestException:
                pass
            time.sleep(1.5 * 2**attempt)
        raise OSError(f"bytes {start} to {stop} of {self.url} failed")

    def read(self, n: int = -1) -> bytes:
        stop = self.size if n < 0 else min(self.pos + n, self.size)
        start, self.pos = self.pos, max(stop, self.pos)
        if stop <= start:
            return b""
        if stop - start >= self.block:
            return self._fetch(start, stop)
        first, last = start // self.block, (stop - 1) // self.block
        for i in range(first, last + 1):
            if i not in self.blocks:
                self.blocks[i] = self._fetch(i * self.block, min((i + 1) * self.block, self.size))
        joined = b"".join(self.blocks[i] for i in range(first, last + 1))
        return joined[start - first * self.block : stop - first * self.block]

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def open_zip(url: str, block: int = 1 << 19) -> zipfile.ZipFile:
    return zipfile.ZipFile(HttpFile(url, block))
