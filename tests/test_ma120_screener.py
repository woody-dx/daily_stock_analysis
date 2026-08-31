# -*- coding: utf-8 -*-
"""MA120 红利选股扫描器（点金术）纯逻辑单元测试（离线，无网络依赖）。"""

from datetime import date, timedelta

import pandas as pd

from src.services.ma120_screener import (
    MA120Thresholds,
    MARKET_LABEL_ABOVE,
    MARKET_LABEL_BELOW,
    OpportunityCluster,
    ScanResult,
    StockSignal,
    ZONE_BUY,
    ZONE_NEAR,
    ZONE_SELL,
    ZONE_UNKNOWN,
    ZONE_WATCH,
    build_report,
    build_universe,
    classify_ratio,
    compute_ey,
    compute_ma120,
    compute_ttm_dps,
    count_independent_opportunities,
    diff_pool,
    gate_failure_reasons,
    group_opportunities,
    is_plus_selected,
    load_pool_state,
    save_pool_state,
)

TODAY = date(2026, 8, 28)


def _thresholds() -> MA120Thresholds:
    return MA120Thresholds()


# ---------------------------------------------------------------------------
# compute_ma120
# ---------------------------------------------------------------------------


def test_compute_ma120_basic():
    closes = [float(i) for i in range(1, 151)]
    ma = compute_ma120(closes)
    assert ma is not None
    assert ma == sum(closes[-120:]) / 120.0


def test_compute_ma120_short_window_returns_none():
    assert compute_ma120([1.0] * 119) is None
    assert compute_ma120([]) is None
    assert compute_ma120(None) is None


def test_compute_ma120_nan_returns_none():
    closes = [1.0] * 125
    closes[10] = float("nan")
    assert compute_ma120(closes) is None


# ---------------------------------------------------------------------------
# classify_ratio
# ---------------------------------------------------------------------------


def test_classify_ratio_boundaries():
    t = _thresholds()
    assert classify_ratio(0.88, t) == ZONE_BUY
    assert classify_ratio(0.7, t) == ZONE_BUY
    assert classify_ratio(0.881, t) == ZONE_NEAR
    assert classify_ratio(0.95, t) == ZONE_NEAR
    assert classify_ratio(0.951, t) == ZONE_WATCH
    assert classify_ratio(1.119, t) == ZONE_WATCH
    assert classify_ratio(1.12, t) == ZONE_SELL
    assert classify_ratio(1.5, t) == ZONE_SELL


def test_classify_ratio_invalid():
    t = _thresholds()
    assert classify_ratio(None, t) == ZONE_UNKNOWN
    assert classify_ratio(float("nan"), t) == ZONE_UNKNOWN


# ---------------------------------------------------------------------------
# compute_ttm_dps
# ---------------------------------------------------------------------------


def _events(rows):
    return pd.DataFrame(
        rows,
        columns=["code", "dps", "progress", "ex_date"],
    )


def test_compute_ttm_dps_window_and_progress():
    in_window = TODAY - timedelta(days=100)
    out_window = TODAY - timedelta(days=400)
    events = _events(
        [
            ("600036", 2.0, "实施分配", in_window),
            ("600036", 0.5, "实施分配", TODAY - timedelta(days=10)),
            ("600036", 1.0, "实施分配", out_window),      # 窗口外，不计入
            ("600036", 3.0, "股东大会通过", in_window),   # 未实施，不计入
            ("000651", 4.0, "实施分配", in_window),
            ("601398", 1.0, "实施分配", None),            # 无除息日，不计入
        ]
    )
    ttm = compute_ttm_dps(events, TODAY)
    assert abs(ttm["600036"] - 2.5) < 1e-9
    assert abs(ttm["000651"] - 4.0) < 1e-9
    assert "601398" not in ttm.index


def test_compute_ttm_dps_empty():
    assert compute_ttm_dps(pd.DataFrame(), TODAY).empty


# ---------------------------------------------------------------------------
# build_universe
# ---------------------------------------------------------------------------


def _snapshot(rows):
    return pd.DataFrame(
        rows,
        columns=["code", "name", "price", "pe", "pb", "mktcap_yi"],
    )


def test_build_universe_gates():
    t = _thresholds()
    snapshot = _snapshot(
        [
            # 正常进池：股息率 5%
            ("600036", "招商银行", 40.0, 6.9, 0.9, 9900.0),
            # 复核带：股息率 2.5%
            ("600900", "长江电力", 28.0, 18.0, 3.0, 6500.0),
            # ST 排除
            ("600001", "*ST测试", 10.0, 5.0, 0.5, 100.0),
            # 退市标记排除
            ("600002", "退市测试", 10.0, 5.0, 0.5, 100.0),
            # 北交所排除
            ("920000", "北交所票", 10.0, 5.0, 0.5, 100.0),
            # PE 超限
            ("600003", "高估值", 10.0, 25.0, 5.0, 100.0),
            # 市值不足
            ("600004", "小市值", 10.0, 5.0, 0.5, 30.0),
        ]
    )
    ttm = pd.Series(
        {
            "600036": 2.0,    # 5%
            "600900": 0.7,    # 2.5%
            "600001": 2.0,
            "600002": 2.0,
            "920000": 2.0,
            "600003": 2.0,    # 20% 也过不了 PE
            "600004": 2.0,
        }
    )
    pool, scan_band = build_universe(snapshot, ttm, t)
    assert pool["code"].tolist() == ["600036"]
    assert scan_band["code"].tolist() == ["600900"]


def test_build_universe_zero_dividend_excluded():
    t = _thresholds()
    snapshot = _snapshot([("600036", "招商银行", 40.0, 6.9, 0.9, 9900.0)])
    pool, scan_band = build_universe(snapshot, pd.Series(dtype=float), t)
    assert pool.empty
    assert scan_band.empty


# ---------------------------------------------------------------------------
# gate_failure_reasons
# ---------------------------------------------------------------------------


def test_gate_failure_reasons():
    t = _thresholds()
    # 股息率掉线：dps/price = 1.0/40 = 2.5% ≤ 3%
    row = pd.Series(
        {"code": "600036", "name": "招商银行", "price": 40.0, "pe": 6.9, "mktcap_yi": 9900.0, "ttm_dps": 1.0}
    )
    reasons = gate_failure_reasons(row, t)
    assert any("股息率" in r for r in reasons)

    # 市值掉线
    row = pd.Series(
        {"code": "600036", "name": "招商银行", "price": 40.0, "pe": 6.9, "mktcap_yi": 40.0, "ttm_dps": 2.0}
    )
    reasons = gate_failure_reasons(row, t)
    assert any("市值" in r for r in reasons)


def test_gate_failure_reasons_zero_price_no_crash():
    """价格缺失/停牌（price=0）且有分红记录时不得除零崩溃。"""
    t = _thresholds()
    row = pd.Series(
        {"code": "600036", "name": "招商银行", "price": 0.0, "pe": 6.9, "mktcap_yi": 9900.0, "ttm_dps": 2.0}
    )
    reasons = gate_failure_reasons(row, t)
    assert any("价格缺失" in r for r in reasons)
    assert not any("股息率" in r for r in reasons)


# ---------------------------------------------------------------------------
# compute_ey
# ---------------------------------------------------------------------------


def _annual_events(rows):
    return pd.DataFrame(rows, columns=["report_period", "dps", "eps"])


def test_compute_ey_basic():
    events = _annual_events(
        [
            ("20231231", 1.4, 5.0),   # payout 0.28
            ("20241231", 1.5, 5.5),   # payout 0.2727
            ("20251231", 1.7, 5.8),   # payout 0.2931
        ]
    )
    ey = compute_ey(events, eps_latest=5.8, price=40.0)
    assert ey is not None
    expected_payout = (0.28 + 1.5 / 5.5 + 1.7 / 5.8) / 3
    assert abs(ey - 5.8 * expected_payout / 40.0) < 1e-9


def test_compute_ey_excludes_special_dividend():
    # payout > 1.0 的年度（特别分红）必须剔除
    events = _annual_events(
        [
            ("20231231", 1.0, 5.0),     # 0.2
            ("20241231", 8.0, 5.0),     # 1.6 -> 剔除
            ("20251231", 1.2, 5.0),     # 0.24
        ]
    )
    ey = compute_ey(events, eps_latest=5.0, price=40.0)
    assert ey is not None
    assert abs(ey - 5.0 * (0.2 + 0.24) / 2 / 40.0) < 1e-9


def test_compute_ey_aggregates_interim_into_fiscal_year():
    """中期分红必须并入会计年度分红总额，而不是作为独立样本污染平均值。"""
    events = pd.DataFrame(
        [
            # 2025 年度：中期 0.5 + 年末 1.2 = 1.7，年报 EPS 5.0 -> payout 0.34
            {"report_period": "20250630", "dps": 0.5, "eps": 2.6},
            {"report_period": "20251231", "dps": 1.2, "eps": 5.0},
            # 2024 年度：仅年度分红
            {"report_period": "20241231", "dps": 1.5, "eps": 5.0},
        ]
    )
    ey = compute_ey(events, eps_latest=5.0, price=40.0)
    assert ey is not None
    expected_payout = (1.7 / 5.0 + 1.5 / 5.0) / 2
    assert abs(ey - 5.0 * expected_payout / 40.0) < 1e-9
    # 错误口径（中期当独立样本）会得到 (0.5/2.6 + 1.2/5.0 + 1.5/5.0)/3 ≈ 0.3256，
    # 与正确口径 0.32 明显不同，确保聚合逻辑生效
    wrong = (0.5 / 2.6 + 1.2 / 5.0 + 1.5 / 5.0) / 3
    assert abs(expected_payout - wrong) > 0.005


def test_compute_ey_uses_most_recent_three_years():
    # 4 个年度数据时只用最近 3 年
    events = _annual_events(
        [
            ("20221231", 5.0, 5.0),   # payout 1.0，但超出 3 年窗口
            ("20231231", 1.0, 5.0),
            ("20241231", 1.0, 5.0),
            ("20251231", 1.0, 5.0),
        ]
    )
    ey = compute_ey(events, eps_latest=5.0, price=40.0)
    assert ey is not None
    assert abs(ey - 5.0 * 0.2 / 40.0) < 1e-9


def test_compute_ey_interim_only_year_skipped():
    # 只有中期事件、无年报事件的年度无法计算全年派息率，应跳过
    events = pd.DataFrame(
        [{"report_period": "20260630", "dps": 0.5, "eps": 2.6}]
    )
    assert compute_ey(events, eps_latest=5.0, price=40.0) is None


def test_compute_ey_missing_inputs():
    events = _annual_events([("20251231", 1.0, 5.0)])
    assert compute_ey(None, 5.0, 40.0) is None
    assert compute_ey(events, None, 40.0) is None
    assert compute_ey(events, 5.0, None) is None
    assert compute_ey(events, 5.0, 0.0) is None
    assert compute_ey(pd.DataFrame(), 5.0, 40.0) is None


def test_compute_ey_no_valid_payout():
    # 全部年度 eps<=0（亏损）时无有效派息率
    events = _annual_events([("20251231", 1.0, -5.0)])
    assert compute_ey(events, eps_latest=5.0, price=40.0) is None


# ---------------------------------------------------------------------------
# is_plus_selected
# ---------------------------------------------------------------------------


def test_is_plus_selected_tiers():
    t = _thresholds()
    # 大市值（>500亿）：ROE > 10
    assert is_plus_selected(0.05, 9900.0, 10.5, t) is True
    assert is_plus_selected(0.05, 9900.0, 9.5, t) is False
    # 小市值（≤500亿）：ROE > 15
    assert is_plus_selected(0.05, 300.0, 15.5, t) is True
    assert is_plus_selected(0.05, 300.0, 12.0, t) is False
    # 股息率不足 4%
    assert is_plus_selected(0.039, 9900.0, 20.0, t) is False
    # 数据缺失
    assert is_plus_selected(None, 9900.0, 20.0, t) is False
    assert is_plus_selected(0.05, None, 20.0, t) is False
    assert is_plus_selected(0.05, 9900.0, None, t) is False


# ---------------------------------------------------------------------------
# diff_pool / 状态持久化
# ---------------------------------------------------------------------------


def test_diff_pool():
    added, removed = diff_pool({"A", "B"}, {"B", "C"})
    assert added == {"C"}
    assert removed == {"A"}


def test_pool_state_roundtrip(tmp_path):
    state = tmp_path / "state.json"
    assert load_pool_state(state) == set()
    save_pool_state(state, ["600036", "000651"])
    assert load_pool_state(state) == {"600036", "000651"}


def test_load_pool_state_corrupt_file(tmp_path):
    state = tmp_path / "bad.json"
    state.write_text("{not json", encoding="utf-8")
    assert load_pool_state(state) == set()


# ---------------------------------------------------------------------------
# thresholds from config
# ---------------------------------------------------------------------------


def test_thresholds_from_config_partial_fields():
    from types import SimpleNamespace

    config = SimpleNamespace(ma120_buy_ratio=0.9, ma120_sell_ratio=1.1)
    t = MA120Thresholds.from_config(config)
    assert t.buy_ratio == 0.9
    assert t.sell_ratio == 1.1
    # 未提供字段回退默认值
    assert t.near_buy_ratio == MA120Thresholds().near_buy_ratio
    assert t.pe_max == MA120Thresholds().pe_max


# ---------------------------------------------------------------------------
# 报告生成
# ---------------------------------------------------------------------------


def _make_result() -> ScanResult:
    signal = StockSignal(
        code="600036",
        name="招商银行",
        industry="银行Ⅱ",
        price=39.43,
        pe=6.9,
        pb=0.9,
        mktcap_yi=9900.0,
        div_yield=0.0511,
        ttm_dps=2.016,
        roe=13.44,
        ma120=42.1,
        ratio=39.43 / 42.1,
        zone=ZONE_NEAR,
        plus_selected=True,
        ey=0.0509,
    )
    return ScanResult(
        as_of="2026-08-28 15:30",
        market_label=MARKET_LABEL_BELOW,
        index_close=3200.0,
        index_ma120=3350.0,
        pool_size=325,
        plus_size=73,
        signals=[signal],
    )


def test_build_report_contains_sections():
    result = _make_result()
    report = build_report(result, _thresholds())
    assert "MA120 红利选股扫描" in report
    assert "买入信号区" in report
    assert "接近击球区" in report
    assert "卖出信号区" in report
    assert "EY 分红缩水预警" in report
    assert "招商银行" in report
    assert "水下" in report
    assert "不构成投资建议" in report


def test_build_report_market_label_above():
    result = _make_result()
    result.market_label = MARKET_LABEL_ABOVE
    report = build_report(result, _thresholds())
    assert "水上" in report


def test_build_report_zone_counts():
    result = _make_result()
    result.signals[0].zone = ZONE_BUY
    report = build_report(result, _thresholds())
    assert "买入信号区（ratio ≤ 0.88，1 只，聚合为 **1 个独立机会**）" in report
    assert "银行Ⅱ簇" in report
    result.signals[0].zone = ZONE_WATCH
    report = build_report(result, _thresholds())
    assert "接近击球区（0.88 ~ 0.95，0 只）" in report
    result.signals[0].zone = ZONE_SELL
    report = build_report(result, _thresholds())
    assert "卖出信号区（ratio ≥ 1.12，1 只）" in report


def test_build_report_warning_signal_without_kline():
    """EY 预警表中的信号可能日线缺失（ma120/ratio 为 None），报表不得崩溃。"""
    result = _make_result()
    unknown = StockSignal(
        code="601398",
        name="工商银行",
        price=6.5,
        pe=6.0,
        pb=0.6,
        mktcap_yi=24000.0,
        div_yield=0.05,
        ttm_dps=0.32,
        roe=10.0,
        ma120=None,
        ratio=None,
        zone=ZONE_UNKNOWN,
        ey=0.015,
        ey_warning=True,
    )
    result.signals.append(unknown)
    report = build_report(result, _thresholds())
    assert "工商银行" in report
    assert "⚠️预警" in report


# ---------------------------------------------------------------------------
# 编排流程测试（monkeypatch 数据层，全程离线）
# ---------------------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402

import src.services.ma120_screener as ms  # noqa: E402
from data_provider import market_snapshot  # noqa: E402


class _StubNotifier:
    def __init__(self):
        self.sent: list = []

    def send(self, content: str, **kwargs) -> bool:
        self.sent.append(content)
        return True


def _orchestration_fixtures():
    """构造编排测试用的数据层夹具（快照/分红/业绩/指数/日线）。"""
    snapshot = pd.DataFrame(
        [
            {"code": "600036", "name": "招商银行", "price": 40.0, "pe": 6.9, "pb": 0.9, "mktcap_yi": 9900.0},
            {"code": "600900", "name": "长江电力", "price": 28.0, "pe": 18.0, "pb": 3.0, "mktcap_yi": 6500.0},
        ]
    )
    today = date.today()
    events = pd.DataFrame(
        [
            # 招行：进池（股息率 5%），中期+年度分红齐全
            {"code": "600036", "name": "招商银行", "report_period": "20250630",
             "dps": 1.0, "eps": 2.9, "progress": "实施分配",
             "ex_date": today - timedelta(days=100), "announce_date": today - timedelta(days=200)},
            {"code": "600036", "name": "招商银行", "report_period": "20251231",
             "dps": 1.0, "eps": 5.8, "progress": "实施分配",
             "ex_date": today - timedelta(days=30), "announce_date": today - timedelta(days=60)},
            # 长江电力：复核带（股息率 2.5%）
            {"code": "600900", "name": "长江电力", "report_period": "20251231",
             "dps": 0.7, "eps": 1.4, "progress": "实施分配",
             "ex_date": today - timedelta(days=30), "announce_date": today - timedelta(days=60)},
        ]
    )
    indicator = pd.DataFrame(
        [
            {"code": "600036", "name": "招商银行", "eps": 5.8, "roe": 13.4},
            {"code": "600900", "name": "长江电力", "eps": 1.4, "roe": 15.5},
        ]
    )
    index_daily = pd.DataFrame(
        {"date": [today - timedelta(days=i) for i in range(130, 0, -1)],
         "close": [4000.0 - i for i in range(130)]}
    )

    kline_prices = {"600036": 34.0, "600900": 29.0}  # 招行 34/40<0.88 买入区；长电仅复核带无 MA120

    def fake_kline(code):
        return code, 40.0, kline_prices.get(code)

    return snapshot, events, indicator, index_daily, fake_kline


def _patch_data_layer(monkeypatch, snapshot, events, indicator, index_daily, fake_kline, failed_periods=None):
    monkeypatch.setattr(market_snapshot, "fetch_market_snapshot", lambda: snapshot)
    monkeypatch.setattr(
        market_snapshot,
        "fetch_dividend_events",
        lambda periods: (events, failed_periods or []),
    )
    monkeypatch.setattr(market_snapshot, "fetch_annual_indicator", lambda period: indicator)
    monkeypatch.setattr(market_snapshot, "fetch_index_daily_close", lambda **kwargs: index_daily)
    monkeypatch.setattr(ms, "_fetch_kline_metric", fake_kline)


def test_run_ma120_scan_happy_path(monkeypatch, tmp_path):
    snapshot, events, indicator, index_daily, fake_kline = _orchestration_fixtures()
    _patch_data_layer(monkeypatch, snapshot, events, indicator, index_daily, fake_kline)

    state = tmp_path / "state.json"
    notifier = _StubNotifier()
    result = ms.run_ma120_scan(
        config=SimpleNamespace(),  # 隔离真实配置，阈值全部走默认值
        send_notification=True,
        notifier=notifier,
        state_path=state,
    )

    assert result is not None
    assert result.pool_size == 1  # 只有招行进池
    assert len(result.signals) == 1
    sig = result.signals[0]
    assert sig.code == "600036"
    assert sig.zone == ZONE_BUY            # 34/40 = 0.85 ≤ 0.88
    assert sig.plus_selected is True       # 股息 5% + 大市值 ROE 13.4>10
    # EY = 5.8 × ((1.0+1.0)/5.8) / 34 = 2.0/34 ≈ 5.88%
    assert sig.ey is not None and abs(sig.ey - 2.0 / 34.0) < 1e-9
    # 长江电力在复核带且 EY = 1.4×0.5/28 = 2.5% < 3%，不进复核榜
    assert result.review_signals == []
    # 大盘：index 收盘 4000-129=3871 < MA120(最近120均值) -> 水下
    assert result.market_label == "水下"
    assert state.exists()
    assert notifier.sent and "MA120 红利选股扫描" in notifier.sent[0]
    assert (tmp_path / "ma120_scan_report.md").exists()
    # 新进池记录（首次运行全部为新进）
    assert len(result.added) == 1 and result.added[0].code == "600036"


def test_run_ma120_scan_partial_dividend_failure_skips_pool_diff(monkeypatch, tmp_path):
    """部分报告期拉取失败时：记录错误、跳过池对比、不写状态文件。"""
    snapshot, events, indicator, index_daily, fake_kline = _orchestration_fixtures()
    _patch_data_layer(
        monkeypatch, snapshot, events, indicator, index_daily, fake_kline,
        failed_periods=["20251231"],
    )

    state = tmp_path / "state.json"
    result = ms.run_ma120_scan(
        send_notification=False,
        notifier=_StubNotifier(),
        state_path=state,
    )

    assert result is not None
    assert any("部分报告期拉取失败" in e for e in result.errors)
    assert result.added == [] and result.removed == []
    assert not state.exists()  # 状态不落盘，防止污染
    assert (tmp_path / "ma120_scan_report.md").exists()  # 报告仍生成


def test_run_ma120_scan_snapshot_failure_returns_none(monkeypatch, tmp_path):
    def boom():
        raise RuntimeError("sina down")

    monkeypatch.setattr(market_snapshot, "fetch_market_snapshot", boom)
    result = ms.run_ma120_scan(
        send_notification=False, notifier=_StubNotifier(), state_path=tmp_path / "s.json"
    )
    assert result is None


def test_run_ma120_scan_dry_run_has_no_side_effects(monkeypatch, tmp_path):
    snapshot, events, indicator, index_daily, fake_kline = _orchestration_fixtures()
    _patch_data_layer(monkeypatch, snapshot, events, indicator, index_daily, fake_kline)

    state = tmp_path / "state.json"
    notifier = _StubNotifier()
    result = ms.run_ma120_scan(
        send_notification=True,  # dry_run 应覆盖该开关
        notifier=notifier,
        state_path=state,
        dry_run=True,
    )

    assert result is not None
    assert result.report_text  # 报告文本仍生成（内存中）
    assert not state.exists()
    assert not (tmp_path / "ma120_scan_report.md").exists()
    assert notifier.sent == []  # 不推送


def test_run_ma120_scan_stale_kline_marks_unknown(monkeypatch, tmp_path):
    """日线陈旧（停牌）的股票区域为数据不足，且计入降级说明。"""
    snapshot, events, indicator, index_daily, _ = _orchestration_fixtures()

    def fake_kline_stale(code):
        return code, None, None

    _patch_data_layer(monkeypatch, snapshot, events, indicator, index_daily, fake_kline_stale)

    result = ms.run_ma120_scan(
        config=SimpleNamespace(),
        send_notification=False,
        notifier=_StubNotifier(),
        state_path=tmp_path / "state.json",
    )
    assert result is not None
    assert all(s.zone == ZONE_UNKNOWN for s in result.signals)
    assert any("日线数据不足" in e for e in result.errors)


def test_fetch_kline_metric_stale_daily_data(monkeypatch):
    """日线最新交易日距今超过阈值时按停牌处理，返回 None 指标。"""
    today = date.today()
    stale_daily = pd.DataFrame(
        {"date": [today - timedelta(days=120 + i) for i in range(130)],
         "close": [10.0] * 130}
    )
    monkeypatch.setattr(market_snapshot, "fetch_daily_close", lambda code, days=400: stale_daily)
    monkeypatch.setattr(ms, "_KLINE_WORKER_SLEEP_SECONDS", 0)

    code, ma120, last_close = ms._fetch_kline_metric("600036")
    assert code == "600036"
    assert ma120 is None and last_close is None

    fresh_daily = pd.DataFrame(
        {"date": [today - timedelta(days=i) for i in range(130, 0, -1)],
         "close": [10.0] * 130}
    )
    monkeypatch.setattr(market_snapshot, "fetch_daily_close", lambda code, days=400: fresh_daily)
    code, ma120, last_close = ms._fetch_kline_metric("600036")
    assert ma120 == 10.0 and last_close == 10.0


# ---------------------------------------------------------------------------
# 机会簇聚合
# ---------------------------------------------------------------------------


def _buy_signal(code: str, name: str, industry: str, ratio: float, div_yield: float = 0.05) -> StockSignal:
    return StockSignal(
        code=code, name=name, industry=industry,
        price=10.0, pe=10.0, pb=1.0, mktcap_yi=100.0,
        div_yield=div_yield, ttm_dps=0.5, roe=12.0,
        ma120=10.0 / ratio, ratio=ratio, zone=ZONE_BUY,
        ey=0.04,
    )


def test_group_opportunities_clusters_by_industry():
    signals = [
        _buy_signal("A1", "化工甲", "化学制品", 0.84),
        _buy_signal("A2", "化工乙", "化学制品", 0.87),
        _buy_signal("B1", "银行甲", "银行Ⅱ", 0.80),
        _buy_signal("C1", "未知行业票", "未知行业", 0.82),
    ]
    clusters = group_opportunities(signals)
    assert [c.strength for c in clusters] == [2, 1, 1]
    assert clusters[0].industry == "化学制品"
    assert clusters[1].industry == "银行Ⅱ"
    # 未知行业的票不聚成一团，各自单成员"未分类"簇
    assert clusters[2].industry == "未分类"
    assert clusters[2].members[0].code == "C1"


def test_count_independent_opportunities_merges_finance():
    """金融三行业共享红利风格因子，合并计 1 个独立机会。"""
    signals = [
        _buy_signal("B1", "银行甲", "银行Ⅱ", 0.85),
        _buy_signal("I1", "保险甲", "保险Ⅱ", 0.86),
        _buy_signal("H1", "化工甲", "化学制品", 0.87),
    ]
    clusters = group_opportunities(signals)
    assert len(clusters) == 3
    assert count_independent_opportunities(clusters) == 2


def test_opportunity_cluster_candidates_two_views():
    cluster = OpportunityCluster(
        industry="化学制品", style_group="",
        members=[
            _buy_signal("A1", "位置最深", "化学制品", 0.80, div_yield=0.03),
            _buy_signal("A2", "股息最高", "化学制品", 0.86, div_yield=0.08),
        ],
    )
    views = dict(cluster.candidates)
    assert views["位置最深"].code == "A1"
    assert views["股息最高"].code == "A2"


def test_opportunity_cluster_candidates_dedup_single_member():
    cluster = OpportunityCluster(
        industry="化学制品", style_group="",
        members=[_buy_signal("A1", "独苗", "化学制品", 0.80, div_yield=0.08)],
    )
    # 单成员时两个视角是同一只票，只保留一个候选
    assert len(cluster.candidates) == 1


def test_opportunity_cluster_position_hint():
    tight = OpportunityCluster(industry="保险Ⅱ", style_group="金融", members=[])
    assert "只持 1 只" in tight.position_hint
    bank = OpportunityCluster(industry="银行Ⅱ", style_group="金融", members=[])
    assert "最多持 2 只" in bank.position_hint
    normal = OpportunityCluster(industry="化学制品", style_group="", members=[])
    assert "最多持 2 只" in normal.position_hint


def test_build_report_style_overlap_warning():
    result = _make_result()
    result.signals = [
        _buy_signal("B1", "银行甲", "银行Ⅱ", 0.85),
        _buy_signal("I1", "保险甲", "保险Ⅱ", 0.86),
        _buy_signal("H1", "化工甲", "化学制品", 0.87),
    ]
    report = build_report(result, _thresholds())
    assert "金融风格重叠" in report
    assert "独立机会" in report


def test_build_report_contains_rhythm_footer():
    report = build_report(_make_result(), _thresholds())
    assert "节奏提示" in report


def test_group_opportunities_ignores_non_buy_zones():
    """非买入区（接近/观望/卖出/未知）信号不参与机会聚合。"""
    sigs = [
        _buy_signal("600001", "甲", "化学制品", 0.85),
        StockSignal(code="600002", name="乙", industry="化学制品",
                    ratio=0.90, zone=ZONE_NEAR),
        StockSignal(code="600003", name="丙", industry="化学制品",
                    ratio=1.20, zone=ZONE_SELL),
        StockSignal(code="600004", name="丁", industry="化学制品",
                    ratio=None, zone=ZONE_UNKNOWN),
    ]
    clusters = group_opportunities(sigs)
    assert len(clusters) == 1
    assert clusters[0].strength == 1


def test_group_opportunities_excludes_non_buy_and_unknown_industry_isolated():
    signals = [
        _buy_signal("600036", "招商银行", "银行Ⅱ", 0.85),
        StockSignal(code="000001", name="平安银行", industry="未知行业",
                    ratio=0.86, zone=ZONE_BUY),
        _buy_signal("600900", "长江电力", "电力", 0.90),  # 非买入区，应排除
    ]
    clusters = group_opportunities(signals)
    labels = [c.industry for c in clusters]
    assert "未知行业" not in labels  # 未知行业不聚团，按"未分类"独立成簇
    assert labels.count("未分类") == 1
