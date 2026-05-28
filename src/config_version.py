# -*- coding: utf-8 -*-
"""
Config hash ve git commit ile strateji versiyon takibi (90 gün roadmap).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional


def generate_config_hash(config_dict: Dict[str, Any]) -> str:
    """
    Sıralı JSON serileştirmesinin SHA256 hash'ini döndürür.
    Aynı config her zaman aynı hash üretir.
    """
    if not config_dict:
        return hashlib.sha256(b"{}").hexdigest()[:16]
    # Sıralı ve deterministik JSON
    try:
        encoded = json.dumps(config_dict, sort_keys=True, default=str).encode("utf-8")
    except (TypeError, ValueError):
        encoded = json.dumps(dict(sorted(config_dict.items())), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def get_git_commit(repo_path: Optional[Path] = None) -> Optional[str]:
    """
    Mevcut git HEAD kısa commit hash'ini döndürür.
    Git yoksa veya hata olursa None.
    """
    try:
        cmd = ["git", "rev-parse", "--short", "HEAD"]
        cwd = Path(repo_path) if repo_path else Path.cwd()
        result = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0 and result.stdout:
            return result.stdout.strip() or None
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass
    return None
