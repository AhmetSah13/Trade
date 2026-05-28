"""
Tez kaydı, terfi ve monitör entegrasyonu için hafif testler.
Proje kökünden çalıştırın: python -m unittest tests.test_thesis
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd


class TestThesisRegistry(unittest.TestCase):
    """thesis_registry modülü: yükleme, kaydetme, doğrulama."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.tmp_path = Path(self.tmpdir) / "active_thesis.yaml"

    def tearDown(self) -> None:
        import shutil
        if Path(self.tmpdir).exists():
            shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _valid_thesis_dict(self):
        return {
            "thesis_name": "test_thesis",
            "status": "active",
            "universe": "semiconductors",
            "ticker_file": "data/tickers_semiconductors.txt",
            "strategy_mode": "breakout_and_volume",
            "holding_days": 10,
            "stop_loss": 0.05,
            "promotion_timestamp": "2025-01-01T12:00:00+00:00",
            "source_experiment_file": "outputs/scenario_runs_summary.csv",
            "validation_metrics": {
                "validation_excess_vs_spy": 0.1,
                "validation_total_trades": 15,
            },
        }

    def test_valid_thesis_load(self) -> None:
        from src.thesis_registry import (
            save_active_thesis,
            load_active_thesis,
            validate_thesis_dict,
        )
        thesis = self._valid_thesis_dict()
        save_active_thesis(thesis, path=self.tmp_path)
        self.assertTrue(self.tmp_path.exists())
        validate_thesis_dict(thesis)
        loaded = load_active_thesis(path=self.tmp_path)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["thesis_name"], "test_thesis")
        self.assertEqual(loaded["holding_days"], 10)
        self.assertEqual(loaded["stop_loss"], 0.05)

    def test_save_then_reload_roundtrip(self) -> None:
        from src.thesis_registry import save_active_thesis, load_active_thesis
        thesis = self._valid_thesis_dict()
        save_active_thesis(thesis, path=self.tmp_path)
        loaded = load_active_thesis(path=self.tmp_path)
        self.assertIsNotNone(loaded)
        for key in ["thesis_name", "universe", "ticker_file", "strategy_mode", "holding_days", "stop_loss"]:
            self.assertEqual(loaded.get(key), thesis.get(key))

    def test_thesis_accepts_version_metadata(self) -> None:
        from src.thesis_registry import save_active_thesis, load_active_thesis, validate_thesis_dict
        from src.strategy_version import get_version_bundle

        thesis = self._valid_thesis_dict()
        thesis.update(get_version_bundle())
        # validate edilmeli ve kaydedilip geri okunabilmeli
        validate_thesis_dict(thesis)
        save_active_thesis(thesis, path=self.tmp_path)
        loaded = load_active_thesis(path=self.tmp_path)
        self.assertIsNotNone(loaded)
        bundle = get_version_bundle()
        for k, v in bundle.items():
            self.assertEqual(loaded.get(k), v)

    def test_invalid_thesis_schema_rejection(self) -> None:
        from src.thesis_registry import validate_thesis_dict
        valid = self._valid_thesis_dict()
        # Eksik zorunlu alan
        bad = valid.copy()
        del bad["thesis_name"]
        with self.assertRaises(ValueError) as ctx:
            validate_thesis_dict(bad)
        self.assertIn("thesis_name", str(ctx.exception))
        # holding_days geçersiz
        bad2 = valid.copy()
        bad2["holding_days"] = "not_a_number"
        with self.assertRaises(ValueError):
            validate_thesis_dict(bad2)
        # stop_loss geçersiz
        bad3 = valid.copy()
        bad3["stop_loss"] = 1.5
        with self.assertRaises(ValueError):
            validate_thesis_dict(bad3)
        # validation_metrics dict değil
        bad4 = valid.copy()
        bad4["validation_metrics"] = "not_a_dict"
        with self.assertRaises(ValueError):
            validate_thesis_dict(bad4)

    def test_thesis_exists_and_load_missing(self) -> None:
        from src.thesis_registry import thesis_exists, load_active_thesis
        self.assertFalse(thesis_exists(path=self.tmp_path))
        self.assertFalse(self.tmp_path.exists())
        loaded = load_active_thesis(path=self.tmp_path)
        self.assertIsNone(loaded)


class TestPromoteThesis(unittest.TestCase):
    """promote_thesis: CSV'den terfi, manuel filtre."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.tmp_csv = Path(self.tmpdir) / "summary.csv"
        self.tmp_thesis = Path(self.tmpdir) / "active_thesis.yaml"
        self.tmp_history = Path(self.tmpdir) / "history"

    def tearDown(self) -> None:
        import shutil
        if Path(self.tmpdir).exists():
            shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_promote_from_minimal_valid_csv(self) -> None:
        from src.promote_thesis import promote_from_csv
        df = pd.DataFrame([
            {
                "experiment_name": "exp1",
                "ticker_file": "data/tickers_semiconductors.txt",
                "universe_label": "tickers_semiconductors",
                "strategy_mode": "breakout_and_volume",
                "holding_days": 10,
                "stop_loss": 0.05,
                "validation_excess_vs_spy": 0.2,
                "validation_total_trades": 12,
                "validation_cumulative_return": 0.15,
            },
        ])
        df.to_csv(self.tmp_csv, index=False)
        thesis = promote_from_csv(
            self.tmp_csv,
            output_thesis_path=self.tmp_thesis,
        )
        self.assertEqual(thesis["thesis_name"], "exp1")
        self.assertEqual(thesis["holding_days"], 10)
        self.assertTrue(self.tmp_thesis.exists())
        # Terfi sırasında history arşivi de oluşmalı
        self.assertTrue(self.tmp_history.exists())
        hist_files = list(self.tmp_history.glob("*.yaml"))
        self.assertGreaterEqual(len(hist_files), 1)

    def test_manual_filtered_promotion(self) -> None:
        from src.promote_thesis import promote_from_csv
        df = pd.DataFrame([
            {
                "experiment_name": "exp_tech",
                "ticker_file": "data/tickers_tech.txt",
                "universe_name": "tech",
                "strategy_mode": "breakout_volume_trend",
                "holding_days": 5,
                "stop_loss": 0.05,
                "validation_excess_vs_spy": 0.1,
                "validation_total_trades": 20,
            },
            {
                "experiment_name": "exp_semis",
                "ticker_file": "data/tickers_semiconductors.txt",
                "universe_name": "semiconductors",
                "strategy_mode": "breakout_and_volume",
                "holding_days": 10,
                "stop_loss": 0.05,
                "validation_excess_vs_spy": 0.25,
                "validation_total_trades": 15,
            },
        ])
        df.to_csv(self.tmp_csv, index=False)
        thesis = promote_from_csv(
            self.tmp_csv,
            universe="semiconductors",
            strategy_mode="breakout_and_volume",
            holding_days=10,
            stop_loss=0.05,
            output_thesis_path=self.tmp_thesis,
        )
        self.assertEqual(thesis["thesis_name"], "exp_semis")
        self.assertEqual(thesis["universe"], "semiconductors")
        self.assertTrue(self.tmp_history.exists())

    def test_promote_filter_no_match_fails(self) -> None:
        from src.promote_thesis import promote_from_csv
        df = pd.DataFrame([
            {
                "experiment_name": "exp1",
                "ticker_file": "data/tickers_tech.txt",
                "universe_label": "tickers_tech",
                "strategy_mode": "breakout_only",
                "holding_days": 5,
                "stop_loss": 0.05,
                "validation_excess_vs_spy": 0.1,
                "validation_total_trades": 10,
            },
        ])
        df.to_csv(self.tmp_csv, index=False)
        with self.assertRaises(ValueError) as ctx:
            promote_from_csv(
                self.tmp_csv,
                universe="semiconductors",
                output_thesis_path=self.tmp_thesis,
            )
        self.assertIn("Filtreye uyan satır yok", str(ctx.exception))


class TestMonitorWhenThesisMissing(unittest.TestCase):
    """Monitör: tez dosyası yoksa çıkış kodu ve mesaj."""

    def test_monitor_exits_gracefully_when_thesis_missing(self) -> None:
        import sys
        from unittest.mock import patch

        # parse_args'un unittest argümanlarını görmemesi için argv'yi geçerli monitör argümanlarıyla değiştir
        argv_backup = sys.argv
        sys.argv = ["current_thesis_monitor", "--period", "6mo"]
        try:
            with patch("src.current_thesis_monitor.load_active_thesis", return_value=None):
                with patch("src.current_thesis_monitor.setup_logging"):
                    from src.current_thesis_monitor import main
                    with self.assertRaises(SystemExit) as ctx:
                        main()
                    self.assertEqual(ctx.exception.code, 1)
        finally:
            sys.argv = argv_backup


class TestThesisLifecycle(unittest.TestCase):
    """History listeleme ve rollback testleri."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.base = Path(self.tmpdir)
        self.active = self.base / "active_thesis.yaml"
        self.history = self.base / "history"

    def tearDown(self) -> None:
        import shutil
        if Path(self.tmpdir).exists():
            shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _write_valid_active(self, name: str, ts: str) -> None:
        from src.thesis_registry import save_active_thesis
        thesis = {
            "thesis_name": name,
            "status": "active",
            "universe": "semiconductors",
            "ticker_file": "data/tickers_semiconductors.txt",
            "strategy_mode": "breakout_and_volume",
            "holding_days": 10,
            "stop_loss": 0.05,
            "promotion_timestamp": ts,
            "source_experiment_file": "outputs/scenario_runs_summary.csv",
            "validation_metrics": {"validation_excess_vs_spy": 0.1, "validation_total_trades": 12},
        }
        save_active_thesis(thesis, path=self.active)

    def test_list_history_empty_when_missing_dir(self) -> None:
        from src.thesis_registry import list_thesis_history
        self.assertEqual(list_thesis_history(history_dir=self.history), [])

    def test_rollback_activates_historical_thesis(self) -> None:
        from src.thesis_registry import archive_thesis, load_thesis_file, rollback_to_thesis
        # 1) Aktif tezi yaz
        self._write_valid_active("active_v1", "2026-03-01T00:00:00+00:00")
        active_before = load_thesis_file(self.active)
        # 2) Aktif tezi history'e arşivle ve bu arşivi rollback hedefi yap
        archived_path = archive_thesis(active_before, history_dir=self.history)
        self.assertTrue(archived_path.exists())
        # 3) Aktif tezi başka bir şeye çevir
        self._write_valid_active("active_v2", "2026-03-02T00:00:00+00:00")
        # 4) Rollback: archived_path -> active
        out = rollback_to_thesis(
            path_or_name=str(archived_path),
            active_path=self.active,
            history_dir=self.history,
        )
        self.assertEqual(out, self.active)
        active_after = load_thesis_file(self.active)
        self.assertEqual(active_after["thesis_name"], "active_v1")
        self.assertEqual(active_after["status"], "active")

    def test_invalid_history_thesis_rejected(self) -> None:
        from src.thesis_registry import rollback_to_thesis
        self.history.mkdir(parents=True, exist_ok=True)
        bad = self.history / "bad.yaml"
        bad.write_text("not: a_valid_thesis\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            rollback_to_thesis(path_or_name=str(bad), active_path=self.active, history_dir=self.history)


class TestResearchMemory(unittest.TestCase):
    """Research memory: log oluşturma, yükleme ve rapor."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.base = Path(self.tmpdir)

    def tearDown(self) -> None:
        import shutil
        if Path(self.tmpdir).exists():
            shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_log_and_load_research_run(self) -> None:
        from src.research_memory import (
            get_runs_dir,
            list_research_runs,
            load_research_run,
            log_research_run,
        )

        top_candidates = [
            {
                "rank": 1,
                "universe": "semiconductors",
                "strategy_mode": "breakout_and_volume",
                "holding_days": 10,
                "stop_loss": 0.05,
                "validation_excess_vs_spy": 0.2,
                "validation_total_trades": 15,
            }
        ]
        path = log_research_run(
            source_csv="outputs/scenario_runs_summary.csv",
            source_runner="test_runner",
            row_count=42,
            top_candidates=top_candidates,
            promoted_thesis_name="test_thesis",
            base_dir=self.base,
        )
        self.assertTrue(path.exists())

        runs_dir = get_runs_dir(base_dir=self.base)
        self.assertTrue(runs_dir.exists())
        runs = list_research_runs(base_dir=self.base)
        self.assertEqual(len(runs), 1)
        data = load_research_run(runs[0])
        self.assertEqual(data["source_csv"], "outputs/scenario_runs_summary.csv")
        self.assertEqual(data["source_runner"], "test_runner")
        self.assertEqual(data["row_count"], 42)
        self.assertEqual(data["promoted_thesis"], "test_thesis")
        self.assertEqual(len(data["top_candidates"]), 1)
        # Versiyon bilgisi de kaydedilmiş olmalı
        self.assertIn("strategy_versions", data)

    def test_generate_research_summary(self) -> None:
        from src.research_memory import generate_research_summary, log_research_run

        # Birkaç küçük kayıt oluştur
        for i in range(2):
            log_research_run(
                source_csv="outputs/scenario_runs_summary.csv",
                source_runner="test_runner",
                row_count=10 + i,
                top_candidates=[
                    {
                        "rank": 1,
                        "universe": "semiconductors",
                        "strategy_mode": "breakout_and_volume",
                        "holding_days": 10,
                        "stop_loss": 0.05,
                        "validation_excess_vs_spy": 0.1 + 0.01 * i,
                        "validation_total_trades": 10 + i,
                    }
                ],
                promoted_thesis_name=f"thesis_{i}",
                base_dir=self.base,
            )

        report_path = generate_research_summary(base_dir=self.base, output_path=None)
        self.assertTrue(report_path.exists())
        text = report_path.read_text(encoding="utf-8")
        self.assertIn("Araştırma Hafızası Raporu", text)
        self.assertIn("thesis_0", text)
        self.assertIn("thesis_1", text)


class TestPromotionDecision(unittest.TestCase):
    """Promotion karar raporu: karar üretimi, kaydetme, caution bayrakları."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.base = Path(self.tmpdir)

    def tearDown(self) -> None:
        import shutil
        if Path(self.tmpdir).exists():
            shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_decision_report_generation_and_save(self) -> None:
        from src.promotion_decision import (
            build_promotion_decision,
            render_promotion_decision_markdown,
            save_promotion_decision,
        )
        from src.strategy_version import get_version_bundle

        df = pd.DataFrame(
            [
                {
                    "universe_name": "semiconductors",
                    "strategy_mode": "breakout_and_volume",
                    "holding_days": 10,
                    "stop_loss": 0.05,
                    "validation_excess_vs_spy": 0.2,
                    "validation_total_trades": 15,
                    "validation_cumulative_return": 0.3,
                },
                {
                    "universe_name": "semiconductors",
                    "strategy_mode": "breakout_and_volume",
                    "holding_days": 7,
                    "stop_loss": 0.05,
                    "validation_excess_vs_spy": 0.18,
                    "validation_total_trades": 12,
                    "validation_cumulative_return": 0.25,
                },
            ]
        )
        thesis = {
            "thesis_name": "test_thesis",
            "universe": "semiconductors",
            "strategy_mode": "breakout_and_volume",
            "holding_days": 10,
            "stop_loss": 0.05,
        }
        decision = build_promotion_decision(
            thesis=thesis,
            source_csv="outputs/scenario_runs_summary.csv",
            source_runner="test_runner",
            ranked_df=df,
            excess_col="validation_excess_vs_spy",
            trades_col="validation_total_trades",
            cumret_col="validation_cumulative_return",
            winrate_col=None,
            manual_filter_used=False,
            filter_params={},
        )
        md = render_promotion_decision_markdown(decision)
        self.assertIn("Promotion Summary", md)
        self.assertIn("Top Candidates", md)
        self.assertIn("Strategy Version Context", md)
        # Versiyon bundle decision içinde yer almalı
        bundle = get_version_bundle()
        for k, v in bundle.items():
            self.assertEqual(decision.get("strategy_versions", {}).get(k), v)
        # Kaydetme
        path = save_promotion_decision(decision, base_dir=self.base, path=None)
        self.assertTrue(path.exists())
        text = path.read_text(encoding="utf-8")
        self.assertIn("Promotion Decision Report", text)

    def test_caution_for_low_trade_count(self) -> None:
        from src.promotion_decision import build_promotion_decision

        df = pd.DataFrame(
            [
                {
                    "universe_name": "semiconductors",
                    "strategy_mode": "breakout_and_volume",
                    "holding_days": 10,
                    "stop_loss": 0.05,
                    "validation_excess_vs_spy": 0.1,
                    "validation_total_trades": 3,  # düşük trade
                }
            ]
        )
        thesis = {
            "thesis_name": "test_low_trades",
            "universe": "semiconductors",
            "strategy_mode": "breakout_and_volume",
            "holding_days": 10,
            "stop_loss": 0.05,
        }
        decision = build_promotion_decision(
            thesis=thesis,
            source_csv="outputs/scenario_runs_summary.csv",
            source_runner="test_runner",
            ranked_df=df,
            excess_col="validation_excess_vs_spy",
            trades_col="validation_total_trades",
            cumret_col=None,
            winrate_col=None,
            manual_filter_used=False,
            filter_params={},
        )
        # Düşük trade sayısı güveni düşürmeli (low veya medium olabilir, ama uyarı bayrağı içermeli)
        flags = decision.get("caution_flags") or []
        self.assertTrue(any("trade" in f for f in flags))


class TestEdgeValidation(unittest.TestCase):
    """Edge validation / robustness analizi için küçük testler."""

    def test_normalization_and_time_stability(self) -> None:
        import pandas as pd
        from src.edge_validation import (
            normalize_experiment_columns,
            compute_time_stability,
        )

        df = pd.DataFrame(
            {
                "universe_label": ["u1", "u1", "u1", "u1"],
                "period": ["1y", "1y", "2y", "2y"],
                "holding_days": [5, 5, 5, 5],
                "stop_loss": [0.05, 0.05, 0.05, 0.05],
                "validation_excess_vs_spy": [0.1, 0.2, 0.15, -0.05],
                "validation_total_trades": [12, 15, 11, 9],
            }
        )
        df_norm, schema = normalize_experiment_columns(df)
        self.assertIsNotNone(schema.period_col)
        time_info = compute_time_stability(df_norm, schema)
        self.assertEqual(len(time_info["rows"]), 2)
        periods = {r["period"] for r in time_info["rows"]}
        self.assertEqual(periods, {"1y", "2y"})

    def test_parameter_and_stop_loss_stability(self) -> None:
        import pandas as pd
        from src.edge_validation import (
            normalize_experiment_columns,
            compute_parameter_stability,
            compute_stop_loss_sensitivity,
        )

        df = pd.DataFrame(
            {
                "holding_days": [5, 5, 10, 10],
                "stop_loss": [0.05, 0.06, 0.05, 0.06],
                "validation_excess_vs_spy": [0.1, 0.11, 0.12, -0.01],
                "validation_total_trades": [12, 14, 11, 9],
            }
        )
        df_norm, schema = normalize_experiment_columns(df)
        p_info = compute_parameter_stability(df_norm, schema)
        self.assertTrue(p_info["rows"])
        # En az iki holding_days değeri pozitif olduğundan plateau True olmalı
        self.assertTrue(p_info["plateau"])

        s_info = compute_stop_loss_sensitivity(df_norm, schema)
        self.assertTrue(s_info["rows"])

    def test_edge_robustness_score_behavior(self) -> None:
        import pandas as pd
        from src.edge_validation import (
            normalize_experiment_columns,
            compute_time_stability,
            compute_parameter_stability,
            compute_stop_loss_sensitivity,
            compute_universe_stability,
            compute_trade_count_diagnostics,
            compute_edge_robustness_score,
        )

        df = pd.DataFrame(
            {
                "universe_label": ["u1", "u1", "u2", "u2"],
                "period": ["1y", "2y", "1y", "2y"],
                "holding_days": [5, 10, 5, 10],
                "stop_loss": [0.05, 0.05, 0.06, 0.06],
                "validation_excess_vs_spy": [0.1, 0.12, 0.08, 0.09],
                "validation_total_trades": [15, 18, 14, 16],
            }
        )
        df_norm, schema = normalize_experiment_columns(df)
        t_info = compute_time_stability(df_norm, schema)
        p_info = compute_parameter_stability(df_norm, schema)
        s_info = compute_stop_loss_sensitivity(df_norm, schema)
        u_info = compute_universe_stability(df_norm, schema)
        tr_info = compute_trade_count_diagnostics(df_norm, schema)
        rob = compute_edge_robustness_score(
            df_norm, t_info, p_info, s_info, u_info, tr_info
        )
        self.assertGreaterEqual(rob["score"], 3)
        self.assertIn("güçlü", rob["category"])

    def test_build_summary_with_minimal_columns(self) -> None:
        import pandas as pd
        from src.edge_validation import (
            normalize_experiment_columns,
            build_edge_validation_summary,
        )

        # Sadece excess ve trades ile minimal bir senaryo; diğer kolonlar yok
        df = pd.DataFrame(
            {
                "validation_excess_vs_spy": [0.1, -0.05, 0.02],
                "validation_total_trades": [5, 8, 12],
            }
        )
        df_norm, schema = normalize_experiment_columns(df)
        text = build_edge_validation_summary(df_norm, schema)
        # Raporun üretilebildiğini ve bazı başlıkların yer aldığını kontrol et
        self.assertIn("Edge Validation / Edge Robustness Raporu", text)
        self.assertIn("Trade Count Diagnostics", text)


class TestMetaAnalytics(unittest.TestCase):
    """Meta analytics: run ve candidate özetleri."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.base = Path(self.tmpdir)

    def tearDown(self) -> None:
        import shutil
        if Path(self.tmpdir).exists():
            shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_meta_analytics_on_small_dataset(self) -> None:
        from src.research_memory import log_research_run
        from src.meta_analytics import (
            load_all_research_runs,
            extract_all_candidates,
            compute_universe_performance,
            compute_strategy_mode_frequency,
            generate_meta_analytics_report,
        )

        # Küçük bir set: iki run, birkaç aday
        for i in range(2):
            top_candidates = [
                {
                    "rank": 1,
                    "universe": "semiconductors",
                    "strategy_mode": "breakout_and_volume",
                    "holding_days": 10,
                    "stop_loss": 0.05,
                    "validation_excess_vs_spy": 0.1 + 0.05 * i,
                    "validation_total_trades": 10 + i,
                },
                {
                    "rank": 2,
                    "universe": "tech",
                    "strategy_mode": "breakout_volume_trend",
                    "holding_days": 5,
                    "stop_loss": 0.05,
                    "validation_excess_vs_spy": 0.01,
                    "validation_total_trades": 8,
                },
            ]
            log_research_run(
                source_csv="outputs/scenario_runs_summary.csv",
                source_runner="test_runner",
                row_count=20,
                top_candidates=top_candidates,
                promoted_thesis_name=f"thesis_{i}",
                base_dir=self.base,
            )

        runs = load_all_research_runs(base_dir=self.base)
        self.assertEqual(len(runs), 2)
        cands = extract_all_candidates(runs)
        self.assertEqual(len(cands), 4)

        uni_perf = compute_universe_performance(cands)
        self.assertTrue(any(r["universe"] == "semiconductors" for r in uni_perf))

        mode_freq = compute_strategy_mode_frequency(cands)
        modes = [m for m, _ in mode_freq]
        self.assertIn("breakout_and_volume", modes)

        # Rapor üretimi (boşta hata vermemeli)
        report_path = generate_meta_analytics_report(base_dir=self.base, output_path=None)
        self.assertTrue(report_path.exists())


class TestRollingEdgeAnalysis(unittest.TestCase):
    """Rolling window edge analizi: pencere üretimi, istatistikler, rapor."""

    def test_build_rolling_windows(self) -> None:
        from src.rolling_edge_analysis import build_rolling_windows
        import pandas as pd
        start = pd.Timestamp("2020-01-01")
        end = pd.Timestamp("2021-07-01")  # 18 ay
        windows = build_rolling_windows(start, end, window_months=6, step_months=3)
        self.assertGreaterEqual(len(windows), 2)
        first_start, first_end = windows[0]
        self.assertEqual(first_start, start)
        self.assertGreaterEqual((first_end - first_start).days, 150)  # ~6 ay
        self.assertLessEqual((first_end - first_start).days, 200)
        # Kronolojik sıra
        for i in range(len(windows) - 1):
            self.assertLess(windows[i][0], windows[i + 1][0])

    def test_rolling_windows_too_short_range(self) -> None:
        from src.rolling_edge_analysis import build_rolling_windows
        import pandas as pd
        start = pd.Timestamp("2021-01-01")
        end = pd.Timestamp("2021-03-15")  # ~2.5 ay, 6 aylık pencere sığmaz
        windows = build_rolling_windows(start, end, window_months=6, step_months=3)
        self.assertEqual(len(windows), 0)

    def test_compute_rolling_statistics(self) -> None:
        from src.rolling_edge_analysis import (
            WindowResult,
            compute_rolling_statistics,
        )
        import pandas as pd
        base = pd.Timestamp("2021-01-01")
        results = [
            WindowResult(base, base + pd.DateOffset(months=6), 10, 0.05, 0.02, 0.5, 0.005),
            WindowResult(
                base + pd.DateOffset(months=3),
                base + pd.DateOffset(months=9),
                8,
                0.03,
                0.01,
                0.5,
                0.004,
            ),
            WindowResult(
                base + pd.DateOffset(months=6),
                base + pd.DateOffset(months=12),
                12,
                -0.02,
                -0.04,
                0.4,
                -0.002,
            ),
        ]
        stats = compute_rolling_statistics(results)
        self.assertEqual(stats["num_windows"], 3)
        self.assertIsNotNone(stats["avg_cumulative_return"])
        self.assertIsNotNone(stats["pct_windows_positive_excess"])
        self.assertIsNotNone(stats["longest_positive_streak"])
        self.assertIsNotNone(stats["longest_negative_streak"])

    def test_build_rolling_edge_summary_synthetic(self) -> None:
        from src.rolling_edge_analysis import (
            RollingConfig,
            WindowResult,
            compute_rolling_statistics,
            build_rolling_edge_summary,
            _rolling_verdict,
        )
        import pandas as pd
        config = RollingConfig(
            ticker_file="data/tickers_semiconductors.txt",
            strategy_mode="breakout_and_volume",
            holding_days=10,
            stop_loss=0.05,
            period="5y",
            window_months=6,
            step_months=3,
            universe_label="semiconductors",
        )
        base = pd.Timestamp("2021-01-01")
        results = [
            WindowResult(base, base + pd.DateOffset(months=6), 12, 0.08, 0.05, 0.55, 0.006),
            WindowResult(
                base + pd.DateOffset(months=3),
                base + pd.DateOffset(months=9),
                10,
                0.06,
                0.03,
                0.52,
                0.005,
            ),
        ]
        stats = compute_rolling_statistics(results)
        verdict = _rolling_verdict(stats, 2)
        text = build_rolling_edge_summary(config, 2, results, stats, verdict)
        self.assertIn("Rolling Window Edge Raporu", text)
        self.assertIn("Tradeable mı? — Özet", text)
        self.assertIn("Pozitif excess oranı", text)
        self.assertIn("En uzun negatif streak", text)
        self.assertIn("Verdict", text)
        self.assertIn("Strategy Under Test", text)
        self.assertIn("Rolling Window Results", text)


class TestStrategyParameterResearch(unittest.TestCase):
    """Breakout lookback ve volume_spike_multiplier deney parametreleri."""

    def test_scenario_expansion_with_new_params(self) -> None:
        from src.scenario_engine import Scenario, expand_scenario
        sc = Scenario(
            name="param_test",
            ticker_files=["data/tickers_semiconductors.txt"],
            periods=["2y"],
            strategy_modes=["breakout_and_volume"],
            holding_days=[5, 10],
            stop_loss=[0.05],
            breakout_lookback=[20, 50],
            volume_spike_multiplier=[1.5, 2.0],
        )
        rows = expand_scenario(sc)
        # 1 ticker × 1 period × 1 mode × 2 holding × 1 stop × 2 breakout × 2 volume = 8
        self.assertEqual(len(rows), 8)
        for r in rows:
            self.assertIn(r["breakout_lookback"], (20, 50))
            self.assertIn(r["volume_spike_multiplier"], (1.5, 2.0))
            self.assertIn(r["holding_days"], (5, 10))

    def test_indicator_override_breakout_lookback(self) -> None:
        import pandas as pd
        from src.indicators import enrich_with_indicators
        # 100 günlük sahte veri; lookback=50 ile PrevHigh20 aslında 50 günlük high olmalı
        # enrich_with_indicators ATR için Low istiyor; sahte veride Low = High - 1
        n = 100
        df = pd.DataFrame(
            {
                "Close": range(100, 100 + n),
                "High": range(100, 100 + n),
                "Low": range(99, 99 + n),
                "Volume": [1e6] * n,
            },
            index=pd.date_range("2024-01-01", periods=n, freq="B"),
        )
        out = enrich_with_indicators(df, breakout_lookback=50)
        self.assertIn("PrevHigh20", out.columns)
        # Son satırda PrevHigh20 = son 50 High'ın max'ı (shift(1) ile bir önceki günün 50 günlük high'ı)
        last_prev_high = out["PrevHigh20"].iloc[-1]
        expected = df["High"].iloc[-51:-1].max()  # -51:-1 = 50 gün
        self.assertEqual(last_prev_high, expected)

    def test_signal_override_volume_multiplier(self) -> None:
        import pandas as pd
        from src.signals import compute_raw_signals_from_row
        # Volume=300, PrevAvgVolume20=100 → 2x için True, 1.5x için True; 3x için False
        row = pd.Series({
            "Close": 110,
            "PrevHigh20": 100,
            "Volume": 300,
            "PrevAvgVolume20": 100,
            "RSI14": 50,
            "SMA20": 105,
            "SMA50": 100,
        })
        sig_15 = compute_raw_signals_from_row(row, volume_spike_multiplier=1.5)
        sig_20 = compute_raw_signals_from_row(row, volume_spike_multiplier=2.0)
        sig_30 = compute_raw_signals_from_row(row, volume_spike_multiplier=3.0)
        self.assertTrue(sig_15["volume_spike"])
        self.assertTrue(sig_20["volume_spike"])
        self.assertFalse(sig_30["volume_spike"])

    def test_experiment_summary_includes_param_columns(self) -> None:
        from src.experiment_runner import ExperimentSummary, summaries_to_dataframe
        # Özet oluşturup CSV sütunlarının varlığını doğrula (ağ çağrısı yok)
        summary = ExperimentSummary(
            experiment_name="param_test_exp",
            ticker_file="data/tickers_semiconductors.txt",
            period="1y",
            total_tickers=10,
            successful_downloads=10,
            evaluated_tickers=10,
            non_zero_score_tickers=5,
            total_trades=20,
            win_rate=0.55,
            average_return=0.01,
            cumulative_return=0.15,
            max_drawdown=0.05,
            spy_return=0.10,
            excess_return_vs_spy=0.05,
            universe_label="semiconductors",
            strategy_mode="breakout_and_volume",
            holding_days=5,
            stop_loss=0.05,
            breakout_lookback=50,
            volume_spike_multiplier=1.5,
        )
        self.assertEqual(summary.breakout_lookback, 50)
        self.assertEqual(summary.volume_spike_multiplier, 1.5)
        df = summaries_to_dataframe([summary])
        self.assertIn("breakout_lookback", df.columns)
        self.assertIn("volume_spike_multiplier", df.columns)
        self.assertEqual(int(df["breakout_lookback"].iloc[0]), 50)
        self.assertEqual(float(df["volume_spike_multiplier"].iloc[0]), 1.5)

    def test_rolling_edge_summary_includes_strategy_params_when_set(self) -> None:
        from src.rolling_edge_analysis import (
            RollingConfig,
            WindowResult,
            compute_rolling_statistics,
            build_rolling_edge_summary,
            _rolling_verdict,
        )
        import pandas as pd
        config = RollingConfig(
            ticker_file="data/tickers_semiconductors.txt",
            strategy_mode="breakout_and_volume",
            holding_days=10,
            stop_loss=0.05,
            period="5y",
            window_months=6,
            step_months=3,
            universe_label="semiconductors",
            breakout_lookback=50,
            volume_spike_multiplier=1.5,
        )
        base = pd.Timestamp("2021-01-01")
        results = [
            WindowResult(base, base + pd.DateOffset(months=6), 12, 0.08, 0.05, 0.55, 0.006),
        ]
        stats = compute_rolling_statistics(results)
        verdict = _rolling_verdict(stats, 1)
        text = build_rolling_edge_summary(config, 1, results, stats, verdict)
        self.assertIn("Breakout lookback: 50", text)
        self.assertIn("Volume spike multiplier: 1.5", text)

