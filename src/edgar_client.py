"""
EDGAR Client (SEC SEC.gov)

Amaç:
- SEC User-Agent zorunluluğunu uygula.
- SEC endpoint'lerinden submissions JSON çek.
- JSON cache ile aynı gün tekrar çalıştırınca ağ çağrılarını azalt.
- Rate limit: her HTTP isteğinden sonra 0.5sn bekle.

Not:
- Bu modül testlerde network çağrısı yapmamalı; unit testler için
  fundamental_signals tarafında client yerine sahte veri enjekte edilebilir.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import requests

from config.paths import DATA_ROOT

logger = logging.getLogger(__name__)


SEC_USER_AGENT_ENV = "SEC_USER_AGENT"

DEFAULT_CACHE_DIR = DATA_ROOT / "edgar_cache"


@dataclass(frozen=True)
class EdgarClientConfig:
    cache_dir: Path = DEFAULT_CACHE_DIR
    use_cache: bool = True
    rate_limit_seconds: float = 0.5


class EdgarClient:
    def __init__(self, config: Optional[EdgarClientConfig] = None) -> None:
        self.config = config or EdgarClientConfig()
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)

        self.user_agent = os.environ.get(SEC_USER_AGENT_ENV, "").strip()
        if not self.user_agent:
            raise EnvironmentError(
                f"{SEC_USER_AGENT_ENV} ortam değişkeni ayarlanmamış. "
                f"Lütfen .env içine ekleyin (ör. {SEC_USER_AGENT_ENV}=isim@email.com)."
            )

        # Cache key'leri (aynı gün tekrar çalıştırma için)
        now = datetime.now(timezone.utc)
        self._today_str = now.strftime("%Y%m%d")

        self._ticker_to_cik_cache_path = (
            self.config.cache_dir / f"{self._today_str}_ticker_to_cik.json"
        )

    def _headers(self) -> dict[str, str]:
        # SEC için User-Agent zorunlu. gzip yerine identity ile daha deterministik olabilir.
        return {
            "User-Agent": self.user_agent,
            "Accept-Encoding": "identity",
        }

    def _cache_path(self, kind: str, key: str) -> Path:
        # JSON cache dosyaları: {today}_{kind}_{key}.json
        safe_key = key.replace("/", "_")
        return self.config.cache_dir / f"{self._today_str}_{kind}_{safe_key}.json"

    def _get_json(self, url: str, cache_path: Optional[Path] = None) -> Any:
        if self.config.use_cache and cache_path is not None and cache_path.exists():
            try:
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Cache okuma hatası (%s): %s", cache_path, exc)

        # Rate limit: isteğin kendisi öncesinde veya sonrasında yapılabilir.
        # Burada isteğin ardından bekliyoruz (0.5sn).
        resp = requests.get(url, headers=self._headers(), timeout=30)
        time.sleep(self.config.rate_limit_seconds)
        resp.raise_for_status()

        data = resp.json()

        if self.config.use_cache and cache_path is not None:
            try:
                cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Cache yazma hatası (%s): %s", cache_path, exc)

        return data

    def _load_ticker_to_cik(self) -> dict[str, str]:
        # Önbellekli mapping: ticker -> cik_str
        if self.config.use_cache and self._ticker_to_cik_cache_path.exists():
            try:
                obj = json.loads(self._ticker_to_cik_cache_path.read_text(encoding="utf-8"))
                if isinstance(obj, dict) and obj:
                    return {str(k).upper(): str(v) for k, v in obj.items()}
            except Exception as exc:  # noqa: BLE001
                logger.warning("ticker_to_cik cache okunamadi: %s", exc)

        # SEC mapping URL:
        # https://www.sec.gov/files/company_tickers.json
        url = "https://www.sec.gov/files/company_tickers.json"
        obj = self._get_json(url)

        mapping: dict[str, str] = {}
        entries: list[Any] = []
        if isinstance(obj, list):
            entries = obj
        elif isinstance(obj, dict):
            # SEC endpoint bazen şöyle döner:
            # - {"data": [...]} (nadir)
            # - {"0": {...}, "1": {...}, ...} (güncel format)
            maybe_entries = obj.get("data")
            if isinstance(maybe_entries, list):
                entries = maybe_entries
            elif all(str(k).isdigit() for k in obj.keys()):
                # numarali anahtarlar => degerler entry'dir
                entries = list(obj.values())
            else:
                entries = []

        for item in entries:
            if not isinstance(item, dict):
                continue
            ticker = str(item.get("ticker") or "").upper().strip()
            cik_str = str(item.get("cik_str") or "").strip()
            if ticker and cik_str:
                mapping[ticker] = cik_str

        if self.config.use_cache:
            try:
                self._ticker_to_cik_cache_path.write_text(
                    json.dumps(mapping, ensure_ascii=False),
                    encoding="utf-8",
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("ticker_to_cik cache yazma hatasi: %s", exc)

        if not mapping:
            raise RuntimeError(
                "company_tickers.json mapping empty (format degisikligi veya cevabi parse edilemedi)"
            )

        return mapping

    def get_cik_for_ticker(self, ticker: str) -> str:
        ticker = ticker.upper().strip()
        mapping = self._load_ticker_to_cik()
        if ticker not in mapping:
            raise KeyError(f"Ticker CIK bulunamadi: {ticker}")
        cik = mapping[ticker]
        # submissions endpoint için 10 haneli cik gerekli
        return str(int(cik)).zfill(10)

    def fetch_submissions(self, ticker: str) -> dict[str, Any]:
        """
        submissions JSON'ını döndürür.
        Cache dosya adı: {today}_submissions_{cik}.json
        """
        cik_10 = self.get_cik_for_ticker(ticker)
        url = f"https://data.sec.gov/submissions/CIK{cik_10}.json"
        cache_path = self._cache_path("submissions", cik_10)
        return self._get_json(url, cache_path=cache_path)

