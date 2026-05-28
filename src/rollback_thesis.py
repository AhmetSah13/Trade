"""
Tez rollback CLI.

History içinden seçilen bir tezi tekrar aktif yapar:
- --file ile tam yol verilebilir
- --name ile history dosya adı veya stem verilebilir (tekil olmalı)

Güvenlik: rollback öncesi mevcut aktif tez history'e arşivlenir.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .thesis_registry import get_default_thesis_path, get_history_dir, rollback_to_thesis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="History tezlerinden birini aktif teze rollback eder.",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="History tez YAML dosyasının tam yolu (örn. theses/history/<dosya>.yaml).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="History dosya adı veya stem (tekil olmalıdır).",
    )
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="Theses kök klasörü (varsayılan: <proje>/theses). Test/özel kullanım için.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.file and not args.name:
        print("Hata: --file veya --name verilmelidir.", file=sys.stderr)
        return 1
    if args.file and args.name:
        print("Hata: --file ve --name aynı anda verilemez.", file=sys.stderr)
        return 1

    base_dir = Path(args.dir) if args.dir else None
    active_path = (base_dir / "active_thesis.yaml") if base_dir else get_default_thesis_path()
    history_dir = get_history_dir(base_dir=base_dir) if base_dir else get_history_dir()

    target = args.file or args.name
    try:
        out = rollback_to_thesis(
            path_or_name=str(target),
            active_path=active_path,
            history_dir=history_dir,
        )
    except FileNotFoundError as e:
        print(f"Hata: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Hata: {e}", file=sys.stderr)
        return 1

    print("Rollback başarılı.")
    print(f"- Yeni aktif tez: {out}")
    print(f"- History klasörü: {history_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

