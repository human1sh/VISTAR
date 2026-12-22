"""Clean public ISRO NRSC Bhoonidhi STAC & download client for VISTAR.

Resolves credentials strictly from explicit arguments, environment variables,
or a local ``.env`` file (supporting both ``BHOONIDHI_USER``/``BHOONIDHI_PASS``
and ``BHOONIDHI_USER_ID``/``BHOONIDHI_PASSWORD``) — never hardcodes secrets.
"""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

BHOONIDHI_BASE_URL = "https://bhoonidhi-api.nrsc.gov.in"


def load_dotenv(env_path: Path) -> dict[str, str]:
    """Minimal zero-dependency .env parser."""
    vals: dict[str, str] = {}
    if not env_path.exists():
        return vals
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def resolve_credentials(
    user_id: str | None = None,
    password: str | None = None,
    project_root: Path | None = None,
) -> tuple[str, str]:
    """Resolve Bhoonidhi credentials from args, env vars, or local ``.env``."""
    root = (project_root or Path.cwd()).resolve()
    local_env = load_dotenv(root / ".env")
    uid = (
        user_id
        or os.environ.get("BHOONIDHI_USER_ID")
        or os.environ.get("BHOONIDHI_USER")
        or local_env.get("BHOONIDHI_USER_ID")
        or local_env.get("BHOONIDHI_USER")
    )
    pwd = (
        password
        or os.environ.get("BHOONIDHI_PASSWORD")
        or os.environ.get("BHOONIDHI_PASS")
        or local_env.get("BHOONIDHI_PASSWORD")
        or local_env.get("BHOONIDHI_PASS")
    )
    if not uid or not pwd:
        raise ValueError(
            "ISRO Bhoonidhi credentials not found. Set BHOONIDHI_USER/BHOONIDHI_PASS "
            "(or BHOONIDHI_USER_ID/BHOONIDHI_PASSWORD) in the environment or local .env."
        )
    return uid, pwd


class BhoonidhiClient:
    """Polite rate-limited STAC search and download client for NRSC Bhoonidhi."""

    def __init__(
        self,
        user_id: str,
        password: str,
        base_url: str = BHOONIDHI_BASE_URL,
        request_delay_sec: float = 3.0,
        max_retries: int = 4,
        timeout_sec: int = 90,
    ) -> None:
        self.user_id = user_id
        self.password = password
        self.base_url = base_url.rstrip("/")
        self.request_delay_sec = request_delay_sec
        self.max_retries = max_retries
        self.timeout_sec = timeout_sec
        self._token: str | None = None
        self._last_dl_ts: float = 0.0

    def authenticate(self, force_refresh: bool = False) -> str:
        if self._token is not None and not force_refresh:
            return self._token
        url = f"{self.base_url}/auth/token"
        payload = json.dumps(
            {"userId": self.user_id, "password": self.password, "grant_type": "password"}
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "*/*", "User-Agent": "VISTAR/2.0"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        token = data.get("access_token") or data.get("token")
        if not token:
            raise RuntimeError("Bhoonidhi auth response missing access token.")
        self._token = str(token)
        return self._token

    def list_collections(self) -> list[str]:
        token = self.authenticate()
        req = urllib.request.Request(
            f"{self.base_url}/data/collections",
            headers={"Authorization": f"Bearer {token}", "Accept": "*/*", "User-Agent": "VISTAR/2.0"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        cols = data.get("collections") if isinstance(data, dict) else data
        return sorted(str(c.get("id", c)) for c in (cols or []))

    def search_stac(
        self,
        collection: str,
        bbox: tuple[float, float, float, float],
        datetime_range: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Query Bhoonidhi STAC API for online free ISRO scenes."""
        token = self.authenticate()
        body: dict[str, Any] = {
            "collections": [collection],
            "bbox": list(bbox),
            "filter": {"args": [{"property": "Online"}, "Y"], "op": "eq"},
            "filter-lang": "cql2-json",
            "limit": int(limit),
        }
        if datetime_range:
            body["datetime"] = datetime_range
        req = urllib.request.Request(
            f"{self.base_url}/data/search",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "*/*",
                "User-Agent": "VISTAR/2.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        feats = list(data.get("features") or [])
        for f in feats:
            f.setdefault("collection", collection)
        return feats

    def download_product(
        self,
        product_id: str,
        collection: str,
        out_zip_path: Path,
    ) -> Path:
        """Download a single Bhoonidhi product with Range resume & ZIP verification."""
        out_zip_path = Path(out_zip_path)
        if out_zip_path.exists():
            try:
                with zipfile.ZipFile(out_zip_path, "r") as zf:
                    if zf.namelist():
                        return out_zip_path
            except zipfile.BadZipFile:
                out_zip_path.unlink(missing_ok=True)

        out_zip_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = out_zip_path.with_suffix(out_zip_path.suffix + ".part")
        qs = urllib.parse.urlencode({"id": product_id, "collection": collection})
        url = f"{self.base_url}/download?{qs}"

        elapsed = time.monotonic() - self._last_dl_ts
        if self._last_dl_ts > 0 and elapsed < self.request_delay_sec:
            time.sleep(self.request_delay_sec - elapsed)

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            force = attempt > 1 and isinstance(last_err, urllib.error.HTTPError) and last_err.code == 401
            token = self.authenticate(force_refresh=force)
            existing = part_path.stat().st_size if part_path.exists() else 0
            headers = {"Authorization": f"Bearer {token}", "Accept": "*/*", "User-Agent": "VISTAR/2.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    status = getattr(resp, "status", 200)
                    mode = "ab" if (existing > 0 and status == 206) else "wb"
                    with open(part_path, mode) as f:
                        while True:
                            chunk = resp.read(524288)
                            if not chunk:
                                break
                            f.write(chunk)
                self._last_dl_ts = time.monotonic()
                with zipfile.ZipFile(part_path, "r") as zf:
                    if not zf.namelist():
                        raise RuntimeError("Downloaded ZIP archive is empty.")
                part_path.replace(out_zip_path)
                return out_zip_path
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code in (402, 403, 404, 424):
                    raise RuntimeError(f"Bhoonidhi rejected {collection}/{product_id} (HTTP {e.code})") from e
                time.sleep(min(60.0, (2**attempt) * 3.0))
            except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead, OSError, zipfile.BadZipFile) as e:
                last_err = e
                if isinstance(e, zipfile.BadZipFile):
                    part_path.unlink(missing_ok=True)
                time.sleep(min(45.0, (2**attempt) * 2.5))

        raise RuntimeError(f"Bhoonidhi download failed for {collection}/{product_id}: {last_err}")
