# -*- coding: utf-8 -*-
"""
===================================
全市场快照数据模块
===================================

职责：
1. 新浪 Market_Center 全市场实时快照（价格 / PE / PB / 总市值）
2. 东方财富 datacenter 分红送配事件（TTM 每股分红、派息率历史）
3. 东方财富 datacenter 年度业绩报表（ROE、EPS）
4. 个股与指数日线收盘价（前复权，用于计算 MA120）

设计说明：
- 东方财富实时行情服务器 push2.eastmoney.com 在部分网络环境不可达，
  全市场快照改走新浪 Market_Center 接口（含 per/pb/mktcap 字段）。
- 分红送配与业绩报表走 datacenter-web.eastmoney.com，日线走
  push2his.eastmoney.com，两者与实时行情服务器相互独立。
- 本模块只负责取数与列标准化，不做业务过滤；接口失败时抛出异常，
  由调用方（MA120 扫描器）决定降级策略。单只股票数据失败不应中断
  整个扫描流程。
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

_SINA_HQ_URL = (
    "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
    "Market_Center.getHQNodeData"
)
_SINA_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://finance.sina.com.cn",
}
# 新浪快照市值单位为万元，此处统一换算为亿元
_MKTCAP_YI_DIVISOR = 10000.0


def _lazy_akshare():
    """延迟导入 akshare，遵循本目录 fetcher 的统一惯例。"""
    import akshare as ak

    return ak


def fetch_market_snapshot() -> pd.DataFrame:
    """拉取沪深京全市场实时快照（新浪 Market_Center 分页接口）。

    Returns:
        DataFrame[code, name, price, pe, pb, mktcap_yi]

    Raises:
        RuntimeError: 任一页请求失败或整体拉取为空。
    """
    import requests

    rows: List[dict] = []
    page = 1
    while page <= 100:
        try:
            resp = requests.get(
                _SINA_HQ_URL,
                params={"page": page, "num": 80, "sort": "symbol", "asc": 1, "node": "hs_a"},
                timeout=15,
                headers=_SINA_HEADERS,
            )
            batch = resp.json()
        except Exception as exc:
            raise RuntimeError(f"新浪全市场快照第 {page} 页拉取失败: {exc}") from exc
        if not batch:
            break
        rows.extend(batch)
        page += 1
        time.sleep(0.15)

    if not rows:
        raise RuntimeError("新浪全市场快照返回为空")

    df = pd.DataFrame(rows)
    for col, target in (
        ("code", "code"),
        ("name", "name"),
        ("trade", "price"),
        ("per", "pe"),
        ("pb", "pb"),
        ("mktcap", "mktcap_yi"),
    ):
        if col not in df.columns:
            raise RuntimeError(f"新浪全市场快照缺少字段: {col}")

    out = pd.DataFrame(
        {
            "code": df["code"].astype(str).str.zfill(6),
            "name": df["name"].astype(str),
            "price": pd.to_numeric(df["trade"], errors="coerce"),
            "pe": pd.to_numeric(df["per"], errors="coerce"),
            "pb": pd.to_numeric(df["pb"], errors="coerce"),
            "mktcap_yi": pd.to_numeric(df["mktcap"], errors="coerce") / _MKTCAP_YI_DIVISOR,
        }
    )
    logger.info("全市场快照拉取完成: %d 只", len(out))
    return out


def fetch_dividend_events(report_periods: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    """拉取多个报告期的分红送配事件（东财 datacenter）。

    Args:
        report_periods: 报告期列表，如 ["20231231", "20241231", "20251231", "20260630"]

    Returns:
        (events, failed_periods) 二元组：
        - events: DataFrame[code, name, report_period, dps, eps, progress, ex_date, announce_date]
          其中 dps 为每股现金分红（元），ex_date/announce_date 为 date 或 None
        - failed_periods: 拉取失败的报告期列表（部分失败不抛异常，由调用方降级处理）

    Raises:
        RuntimeError: 全部报告期拉取失败。
    """
    ak = _lazy_akshare()
    frames = []
    failed_periods: List[str] = []
    for period in report_periods:
        try:
            raw = ak.stock_fhps_em(date=period)
        except Exception as exc:
            logger.warning("分红送配事件拉取失败(report_period=%s): %s", period, exc)
            failed_periods.append(period)
            continue
        if raw is None or raw.empty:
            continue
        frame = pd.DataFrame(
            {
                "code": raw["代码"].astype(str).str.zfill(6),
                "name": raw["名称"].astype(str),
                "report_period": period,
                "dps": pd.to_numeric(raw["现金分红-现金分红比例"], errors="coerce") / 10.0,
                "eps": pd.to_numeric(raw["每股收益"], errors="coerce"),
                "progress": raw["方案进度"].astype(str),
                "ex_date": pd.to_datetime(raw["除权除息日"], errors="coerce").dt.date,
                "announce_date": pd.to_datetime(raw["最新公告日期"], errors="coerce").dt.date,
            }
        )
        frames.append(frame)

    if not frames:
        raise RuntimeError("分红送配事件全部报告期拉取失败")

    events = pd.concat(frames, ignore_index=True)
    logger.info(
        "分红送配事件拉取完成: %d 条（成功 %d / 失败 %d 个报告期）",
        len(events),
        len(frames),
        len(failed_periods),
    )
    return events, failed_periods


def fetch_annual_indicator(report_period: str) -> pd.DataFrame:
    """拉取年度业绩报表（东财 datacenter，用于 ROE、EPS、行业标签）。

    Returns:
        DataFrame[code, name, eps, roe, industry]（按最新公告去重）
    """
    ak = _lazy_akshare()
    raw = ak.stock_yjbb_em(date=report_period)
    if raw is None or raw.empty:
        raise RuntimeError(f"业绩报表拉取为空(report_period={report_period})")

    industry = (
        raw["所处行业"].astype(str)
        if "所处行业" in raw.columns
        else pd.Series([""] * len(raw), index=raw.index)
    )
    df = pd.DataFrame(
        {
            "code": raw["股票代码"].astype(str).str.zfill(6),
            "name": raw["股票简称"].astype(str),
            "eps": pd.to_numeric(raw["每股收益"], errors="coerce"),
            "roe": pd.to_numeric(raw["净资产收益率"], errors="coerce"),
            "industry": industry,
            "announce_date": pd.to_datetime(raw["最新公告日期"], errors="coerce").dt.date,
        }
    )
    df = df.sort_values("announce_date").drop_duplicates("code", keep="last")
    logger.info("业绩报表拉取完成: %d 只(report_period=%s)", len(df), report_period)
    return df[["code", "name", "eps", "roe", "industry"]]


def _tx_symbol(code: str) -> str:
    """东财纯数字代码转腾讯前缀格式（sh600519 / sz000651）。"""
    if code.startswith(("60", "68")):
        return f"sh{code}"
    return f"sz{code}"


def _normalize_close_df(raw: pd.DataFrame, date_col: str, close_col: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(raw[date_col], errors="coerce").dt.date,
            "close": pd.to_numeric(raw[close_col], errors="coerce"),
        }
    ).dropna(subset=["close"])


# 东财日线连续失败计数：超过阈值后本会话内直接走腾讯备源，
# 避免东财被限流时每只股票都空耗重试等待（对齐 data_provider 的熔断哲学）。
_EM_KLINE_LOCK = threading.Lock()
_EM_KLINE_CONSECUTIVE_FAILURES = 0
_EM_KLINE_SKIP_THRESHOLD = 3


def _fetch_daily_close_em(code: str, days: int) -> Optional[pd.DataFrame]:
    """东财 push2his 日线（前复权），单次尝试。"""
    ak = _lazy_akshare()
    start = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
    end = datetime.now().strftime("%Y%m%d")
    raw = ak.stock_zh_a_hist(
        symbol=code, period="daily", start_date=start, end_date=end, adjust="qfq"
    )
    if raw is None or raw.empty:
        return None
    return _normalize_close_df(raw, "日期", "收盘")


def _fetch_daily_close_tx(code: str, days: int) -> Optional[pd.DataFrame]:
    """腾讯日线（前复权）备源，含一次重试。"""
    ak = _lazy_akshare()
    start = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
    end = datetime.now().strftime("%Y%m%d")
    last_error: Optional[Exception] = None
    for attempt in range(2):
        try:
            raw = ak.stock_zh_a_hist_tx(
                symbol=_tx_symbol(code),
                start_date=start,
                end_date=end,
                adjust="qfq",
            )
            if raw is None or raw.empty:
                return None
            return _normalize_close_df(raw, "date", "close")
        except Exception as exc:
            last_error = exc
            time.sleep(1.0 * (attempt + 1))
    logger.warning("腾讯日线备源拉取失败(code=%s): %s", code, last_error)
    return None


def fetch_daily_close(code: str, days: int = 400) -> Optional[pd.DataFrame]:
    """拉取个股日线收盘价（前复权）。

    数据源顺序：东财 push2his（主源）-> 腾讯（备源）。
    东财连续失败达到熔断阈值后，本会话内直接走备源。

    Args:
        code: 6 位股票代码
        days: 回看自然日数（MA120 需要 ≥120 个交易日，默认 400 天冗余）

    Returns:
        DataFrame[date, close]；主备源均失败返回 None（不抛异常，由调用方降级）。
    """
    global _EM_KLINE_CONSECUTIVE_FAILURES

    with _EM_KLINE_LOCK:
        em_available = _EM_KLINE_CONSECUTIVE_FAILURES < _EM_KLINE_SKIP_THRESHOLD

    if em_available:
        try:
            df = _fetch_daily_close_em(code, days)
            with _EM_KLINE_LOCK:
                _EM_KLINE_CONSECUTIVE_FAILURES = 0
            return df
        except Exception as exc:
            with _EM_KLINE_LOCK:
                _EM_KLINE_CONSECUTIVE_FAILURES += 1
                failures = _EM_KLINE_CONSECUTIVE_FAILURES
            if failures == _EM_KLINE_SKIP_THRESHOLD:
                logger.warning(
                    "东财日线连续失败 %d 次，本会话剩余请求直接走腾讯备源", failures
                )
            else:
                logger.warning("东财日线拉取失败(code=%s): %s", code, exc)
    return _fetch_daily_close_tx(code, days)


def fetch_index_daily_close(symbol: str = "000001", days: int = 400) -> Optional[pd.DataFrame]:
    """拉取指数日线收盘价（默认上证指数），用于大盘 MA120 标签。

    优先东财 push2his（index_zh_a_hist），失败后退回新浪（stock_zh_index_daily）。

    Returns:
        DataFrame[date, close]；两个来源都失败返回 None（不抛异常）。
    """
    ak = _lazy_akshare()
    start = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
    end = datetime.now().strftime("%Y%m%d")

    try:
        raw = ak.index_zh_a_hist(
            symbol=symbol, period="daily", start_date=start, end_date=end
        )
        if raw is not None and not raw.empty:
            return _normalize_close_df(raw, "日期", "收盘")
    except Exception as exc:
        logger.warning("指数日线拉取失败(东财, symbol=%s): %s", symbol, exc)

    try:
        sina_symbol = f"sh{symbol}" if not symbol.startswith(("sh", "sz")) else symbol
        raw = ak.stock_zh_index_daily(symbol=sina_symbol)
        if raw is not None and not raw.empty:
            return _normalize_close_df(raw, "date", "close")
    except Exception as exc:
        logger.warning("指数日线拉取失败(新浪, symbol=%s): %s", symbol, exc)

    return None
