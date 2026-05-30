from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

from .config import load_kap_event_research_config
from .kap_event_ingestion import run_kap_event_research_only


def run(config_path: str) -> dict[str, object]:
    config = load_kap_event_research_config(config_path)
    if not config.enabled:
        return {
            "status": "SKIPPED",
            "mode": "KAP_EVENT_RESEARCH_ONLY",
            "reason": "kap_event_research.enabled is false",
        }
    generated_at = datetime.now(timezone.utc).isoformat()
    return run_kap_event_research_only(config, generated_at)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only BIST KAP event research runner (isolated from US scoring pipeline)."
    )
    parser.add_argument(
        "--config",
        default="configs/kap_event_research.yaml",
        help="Path to KAP-only YAML config.",
    )
    args = parser.parse_args()
    result = run(args.config)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
