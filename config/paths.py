"""
Project path constants — Tek kaynak bu dosyadır.
Tüm modüller path string'lerini buradan import eder.
"""

from pathlib import Path

from dotenv import load_dotenv

# .env dosyasını otomatik yükle (varsa)
_ENV_FILE = Path(__file__).parent.parent / ".env"
if _ENV_FILE.exists():
    load_dotenv(_ENV_FILE)

# ── Root ────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent

# ── Data ────────────────────────────────────────────────────
DATA_ROOT = PROJECT_ROOT / "data"
MARKET_DATA_ROOT = DATA_ROOT / "market_data"
TICKER_FILE = DATA_ROOT / "tickers_nasdaq100.txt"
BENCHMARKS_DIR = MARKET_DATA_ROOT / "benchmarks"

# ── Configs ─────────────────────────────────────────────────
CONFIGS_DIR = PROJECT_ROOT / "configs"
BASELINE_CONFIG = CONFIGS_DIR / "baseline.yaml"
REGIME_CONFIG = CONFIGS_DIR / "regime_rules.yaml"
TRADING_CONTROL = CONFIGS_DIR / "trading_control_rules.yaml"
VALIDATION_RULES = CONFIGS_DIR / "validation_rules.yaml"
LIVE_GATE_RULES = CONFIGS_DIR / "live_gate_rules.yaml"
STRATEGIES_CONFIG = CONFIGS_DIR / "strategies.yaml"

# ── Outputs ─────────────────────────────────────────────────
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
PAPER_TRADING_OUTPUT = OUTPUTS_ROOT / "paper_trading_pipeline"
# Paper equity tracker: paper_equity_tracker.csv
PAPER_EQUITY_TRACKER = PAPER_TRADING_OUTPUT / "paper_equity_tracker.csv"
DAILY_RUN_OUTPUT = OUTPUTS_ROOT / "daily_run"
RESEARCH_OUTPUT = OUTPUTS_ROOT / "research_results"
REGIME_SERIES_PATH = RESEARCH_OUTPUT / "market_regime_series.csv"
SCENARIO_RUNS_SUMMARY = OUTPUTS_ROOT / "experiments" / "scenario_runs_summary.csv"

# ── Order plans ─────────────────────────────────────────────
ORDER_PLANS_DIR = OUTPUTS_ROOT / "daily_run" / "order_plans"

