# -*- coding: utf-8 -*-
"""
===================================
MA120 红利选股扫描器（点金术）
===================================

职责：
1. 基本面闸门：PE / 股息率(TTM) / 总市值 / 非 ST / 上市时长（≥120 交易日）
2. 技术面分级：现价相对 MA120（前复权）位置划分 买入/接近/观望/卖出 区
3. 标注层：EY（预期股息率）分红缩水预警、精选标签（PLUS）、大盘 MA120 标签
4. 池成员变动日志（防幸存者偏差）与通知推送

设计说明：
- 本模块不直接 import akshare；数据获取统一走 data_provider.market_snapshot，
  纯逻辑函数与编排流程分离，便于离线单元测试。
- 降级原则：单只股票日线失败 -> 该股标记"数据不足"；ROE / 指数 / EY 数据
  缺失 -> 对应标注降级；通知发送失败 -> 记录日志；以上均不阻断扫描。
- 仅全市场快照或分红事件拉取失败才中止扫描（返回 None）。
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

ZONE_BUY = "buy"        # 🟢 买入信号区：ratio ≤ 0.88
ZONE_NEAR = "near"      # 🟡 接近击球区：0.88 < ratio ≤ 0.95
ZONE_WATCH = "watch"    # ⚪ 观望/持有区：0.95 < ratio < 1.12
ZONE_SELL = "sell"      # 🔴 卖出信号区：ratio ≥ 1.12
ZONE_UNKNOWN = "unknown"  # 数据不足（日线缺失或上市不足 120 交易日）

ZONE_LABELS = {
    ZONE_BUY: "🟢买入区",
    ZONE_NEAR: "🟡接近区",
    ZONE_WATCH: "⚪观望区",
    ZONE_SELL: "🔴卖出区",
    ZONE_UNKNOWN: "⚪数据不足",
}

MARKET_LABEL_ABOVE = "水上"
MARKET_LABEL_BELOW = "水下"
MARKET_LABEL_UNKNOWN = "未知"

MA120_WINDOW = 120
_DEFAULT_STATE_PATH = Path("data") / "ma120_scan_state.json"
_MAX_KLINE_WORKERS = 2
_KLINE_WORKER_SLEEP_SECONDS = 0.3
_KLINE_STALE_DAYS = 15  # 日线最新交易日距今超过该自然日数视为停牌/数据中断

# 沪深 A 股代码前缀（排除北交所）
_HS_A_PREFIXES = ("60", "68", "00", "30")

# ---------------------------------------------------------------------------
# 簇结构常量
# 依据 research/mrdang-dynamic-dividend-yield/cluster_rotation_study.md 的 5 年相关性实测：
# - 金融三行业共享红利风格因子（银行 vs 保险相关性 0.69 > 银行内部 0.585），
#   跨行业同持属重复下注，报告需合并提示
# - 保险/证券/白酒内部相关性 ≥0.7，属紧簇：同簇持仓上限 1 只
# - 银行内部相关性 0.585：第 2 只仍有分散价值（方差约 -21%），上限 2 只
# ---------------------------------------------------------------------------

_STYLE_FINANCE = "金融"
_FINANCE_INDUSTRIES = {"银行Ⅱ", "保险Ⅱ", "证券Ⅱ"}
_TIGHT_INDUSTRIES = {"保险Ⅱ", "证券Ⅱ", "白酒Ⅱ"}  # 内部相关性 ≥0.7
_INDUSTRY_POSITION_CAPS = {"银行Ⅱ": 2}
_DEFAULT_POSITION_CAP = 2
_INDUSTRY_UNKNOWN = "未知行业"


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class MA120Thresholds:
    """MA120 扫描阈值（默认值与 research/STRATEGY_SPEC_V1.md 定稿一致）。"""

    buy_ratio: float = 0.88
    sell_ratio: float = 1.12
    near_buy_ratio: float = 0.95
    pe_max: float = 20.0
    div_yield_min: float = 0.03
    div_yield_scan: float = 0.02
    mktcap_min_yi: float = 50.0
    ey_warning_min: float = 0.02
    ey_review_min: float = 0.03
    plus_div_yield_min: float = 0.04
    plus_roe_large: float = 10.0
    plus_roe_small: float = 15.0
    plus_large_cap_yi: float = 500.0

    @classmethod
    def from_config(cls, config) -> "MA120Thresholds":
        """从 Config 单例构建阈值，缺省字段回退默认值。"""
        defaults = cls()
        return cls(
            **{
                fld: getattr(config, f"ma120_{fld}", getattr(defaults, fld))
                for fld in defaults.__dataclass_fields__
            }
        )


@dataclass
class StockSignal:
    """单只股票的扫描结果。"""

    code: str
    name: str
    price: Optional[float] = None
    pe: Optional[float] = None
    pb: Optional[float] = None
    mktcap_yi: Optional[float] = None
    div_yield: Optional[float] = None      # TTM 股息率（已实施分红口径）
    ttm_dps: Optional[float] = None
    roe: Optional[float] = None            # 最新年报 ROE（百分比数值）
    industry: str = _INDUSTRY_UNKNOWN      # 行业标签（东财业绩报表口径）
    ma120: Optional[float] = None
    ratio: Optional[float] = None          # 现价 / MA120
    zone: str = ZONE_UNKNOWN
    plus_selected: bool = False            # 精选标签（PLUS 条件）
    ey: Optional[float] = None             # 预期股息率（MR Dang 口径）
    ey_warning: bool = False               # ⚠️ 池内 EY 低于预警线
    ey_review: bool = False                # 👁 复核带（TTM 差一口气但 EY 达标）


@dataclass
class PoolChange:
    """池成员变动记录（防幸存者偏差的关键输出）。"""

    code: str
    name: str
    reason: str


@dataclass
class ScanResult:
    """一次完整扫描的结果汇总。"""

    as_of: str
    market_label: str = MARKET_LABEL_UNKNOWN
    index_close: Optional[float] = None
    index_ma120: Optional[float] = None
    pool_size: int = 0
    plus_size: int = 0
    signals: List[StockSignal] = field(default_factory=list)
    review_signals: List[StockSignal] = field(default_factory=list)
    added: List[PoolChange] = field(default_factory=list)
    removed: List[PoolChange] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    report_text: str = ""

    def signals_in_zone(self, zone: str) -> List[StockSignal]:
        return [s for s in self.signals if s.zone == zone]


# ---------------------------------------------------------------------------
# 纯逻辑函数（离线可测）
# ---------------------------------------------------------------------------


def compute_ma120(closes: Sequence[float]) -> Optional[float]:
    """计算 MA120；不足 120 个样本返回 None。"""
    if closes is None or len(closes) < MA120_WINDOW:
        return None
    try:
        window = [float(v) for v in closes[-MA120_WINDOW:]]
    except (TypeError, ValueError):
        return None
    if any(v != v for v in window):  # NaN 检查
        return None
    return sum(window) / MA120_WINDOW


def classify_ratio(ratio: Optional[float], thresholds: MA120Thresholds) -> str:
    """按 ratio 划分区间（闭区间边界与定稿一致）。"""
    if ratio is None or ratio != ratio:  # None 或 NaN
        return ZONE_UNKNOWN
    if ratio <= thresholds.buy_ratio:
        return ZONE_BUY
    if ratio <= thresholds.near_buy_ratio:
        return ZONE_NEAR
    if ratio < thresholds.sell_ratio:
        return ZONE_WATCH
    return ZONE_SELL


def compute_ttm_dps(events: pd.DataFrame, today: date) -> pd.Series:
    """汇总近 365 天已实施除息的每股现金分红（TTM 口径）。

    events 需含列: code, dps, progress, ex_date
    """
    if events is None or events.empty:
        return pd.Series(dtype=float)

    impl = events[events["progress"].astype(str).str.contains("实施", na=False)].copy()
    impl = impl[impl["ex_date"].notna()]
    window_start = today - timedelta(days=365)
    impl = impl[
        (impl["ex_date"] >= window_start) & (impl["ex_date"] <= today)
    ]
    impl = impl.dropna(subset=["dps"])
    if impl.empty:
        return pd.Series(dtype=float)
    return impl.groupby("code")["dps"].sum()


def build_universe(
    snapshot: pd.DataFrame,
    ttm_dps: pd.Series,
    thresholds: MA120Thresholds,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """应用基本面闸门，返回（红利白马池, 复核扫描带）。

    池条件：沪深 A 股 + 非 ST/退 + 0 < PE < pe_max + 市值 > 下限
            + 股息率(TTM) > div_yield_min
    扫描带：其余闸门通过但股息率落在 (div_yield_scan, div_yield_min]，
            供 EY 复核标注（👁）。
    """
    df = snapshot.copy()
    df["ttm_dps"] = df["code"].map(ttm_dps)
    df["ttm_dps"] = pd.to_numeric(df["ttm_dps"], errors="coerce")
    df["div_yield"] = df["ttm_dps"] / df["price"]

    base = (
        df["code"].astype(str).str.startswith(_HS_A_PREFIXES)
        & ~df["name"].astype(str).str.contains("ST|退", na=False)
        & (df["price"] > 0)
        & (df["pe"] > 0)
        & (df["pe"] < thresholds.pe_max)
        & (df["mktcap_yi"] > thresholds.mktcap_min_yi)
        & (df["ttm_dps"] > 0)
    )
    pool = df[base & (df["div_yield"] > thresholds.div_yield_min)].copy()
    scan_band = df[
        base
        & (df["div_yield"] > thresholds.div_yield_scan)
        & (df["div_yield"] <= thresholds.div_yield_min)
    ].copy()
    return pool, scan_band


def gate_failure_reasons(row: pd.Series, thresholds: MA120Thresholds) -> List[str]:
    """对掉出池的股票给出可读的闸门失败原因。"""
    reasons: List[str] = []
    name = str(row.get("name", ""))
    code = str(row.get("code", ""))
    if not code.startswith(_HS_A_PREFIXES):
        reasons.append("非沪深A股")
    if "ST" in name or "退" in name:
        reasons.append("ST/退市风险")
    pe = row.get("pe")
    price = row.get("price")
    mktcap = row.get("mktcap_yi")
    dps = row.get("ttm_dps")
    price_ok = pd.notna(price) and price > 0
    if not price_ok:
        reasons.append("价格缺失/停牌")
    if pd.isna(pe) or not (pe > 0):
        reasons.append("PE缺失/亏损")
    elif pe >= thresholds.pe_max:
        reasons.append(f"PE≥{thresholds.pe_max:g}")
    if pd.isna(mktcap) or mktcap <= thresholds.mktcap_min_yi:
        reasons.append(f"市值≤{thresholds.mktcap_min_yi:g}亿")
    if pd.isna(dps) or not (dps > 0):
        reasons.append("近一年无现金分红")
    elif price_ok and dps / price <= thresholds.div_yield_min:
        reasons.append(f"股息率≤{thresholds.div_yield_min * 100:g}%")
    return reasons or ["数据波动或阈值边界"]


def compute_ey(
    events: pd.DataFrame,
    eps_latest: Optional[float],
    price: Optional[float],
    max_years: int = 3,
) -> Optional[float]:
    """计算预期股息率 EY = 预期EPS × 近N个会计年度平均派息率 ÷ 现价。

    派息率按会计年度聚合（对齐 spec §2.3 的"年度现金分红总额 ÷ 归母净利润"）：
    - 某会计年度的分红总额 = 该年度已实施的中期 + 年度每股分红之和
    - 分母取该年度年报事件的 EPS；无年报事件的年度跳过
    - 剔除派息率在 (0, 1] 区间之外的样本（>1 视为特别分红/侵蚀本金）
    - 任一输入缺失或无有效派息率样本时返回 None（调用方降级为"数据不足"）
    """
    if eps_latest is None or price is None or price <= 0:
        return None
    if events is None or events.empty:
        return None

    df = events.copy()
    df["report_period"] = df["report_period"].astype(str)
    df["fiscal_year"] = df["report_period"].str[:4]

    payouts_by_year: Dict[str, float] = {}
    for year, grp in df.groupby("fiscal_year"):
        annual_rows = grp[grp["report_period"].str.endswith("1231")]
        annual_eps = pd.to_numeric(annual_rows["eps"], errors="coerce")
        annual_eps = annual_eps[annual_eps > 0]
        if annual_eps.empty:
            continue
        eps_fy = float(annual_eps.iloc[-1])
        fiscal_dps = float(pd.to_numeric(grp["dps"], errors="coerce").fillna(0.0).sum())
        if fiscal_dps <= 0:
            continue
        payout = fiscal_dps / eps_fy
        if 0 < payout <= 1.0:
            payouts_by_year[year] = payout

    if not payouts_by_year:
        return None
    recent = sorted(payouts_by_year)[-max_years:]
    payout_avg = sum(payouts_by_year[y] for y in recent) / len(recent)
    return float(eps_latest) * payout_avg / float(price)


def is_plus_selected(
    div_yield: Optional[float],
    mktcap_yi: Optional[float],
    roe: Optional[float],
    thresholds: MA120Thresholds,
) -> bool:
    """精选标签：股息率(TTM) > 4% 且 ROE 按市值分层达标。"""
    if div_yield is None or mktcap_yi is None or roe is None:
        return False
    if div_yield <= thresholds.plus_div_yield_min:
        return False
    if mktcap_yi > thresholds.plus_large_cap_yi:
        return roe > thresholds.plus_roe_large
    return roe > thresholds.plus_roe_small


def diff_pool(
    prev_codes: Set[str], curr_codes: Set[str]
) -> Tuple[Set[str], Set[str]]:
    """池成员变动：返回（新进, 掉出）。"""
    added = set(curr_codes) - set(prev_codes)
    removed = set(prev_codes) - set(curr_codes)
    return added, removed


# ---------------------------------------------------------------------------
# 机会簇聚合（同行业信号 = 同一个下注机会）
# ---------------------------------------------------------------------------


@dataclass
class OpportunityCluster:
    """买入区信号按行业聚合后的"独立机会"。"""

    industry: str                       # 行业标签（未知行业时为"未分类"）
    style_group: str                    # 风格簇（"金融"），空串表示无
    members: List[StockSignal] = field(default_factory=list)

    @property
    def strength(self) -> int:
        return len(self.members)

    @property
    def position_hint(self) -> str:
        if self.industry in _TIGHT_INDUSTRIES:
            return "紧簇（相关性≥0.7）：只持 1 只"
        cap = _INDUSTRY_POSITION_CAPS.get(self.industry, _DEFAULT_POSITION_CAP)
        return f"建议最多持 {cap} 只"

    @property
    def candidates(self) -> List[Tuple[str, StockSignal]]:
        """簇内双视角候选：位置最深（恐慌最极端）+ 股息最高（安全垫最厚）。"""
        picked: List[Tuple[str, StockSignal]] = []
        valid = [m for m in self.members if m.ratio is not None]
        if not valid:
            return picked
        deepest = min(valid, key=lambda s: s.ratio)
        picked.append(("位置最深", deepest))
        with_yield = [m for m in valid if m.div_yield is not None]
        if with_yield:
            richest = max(with_yield, key=lambda s: s.div_yield)
            if richest.code != deepest.code:
                picked.append(("股息最高", richest))
        return picked


def group_opportunities(signals: List[StockSignal]) -> List[OpportunityCluster]:
    """把买入区信号按行业簇聚合为独立机会。

    - 行业未知的信号各自成"未分类"单成员簇（避免误聚成一团）
    - 簇按强度（触发数）降序、同强度按最小 ratio 升序排列
    """
    grouped: Dict[str, List[StockSignal]] = {}
    for s in signals:
        if s.zone != ZONE_BUY or s.ratio is None:
            continue
        key = s.industry if s.industry and s.industry != _INDUSTRY_UNKNOWN else f"_unclassified_{s.code}"
        grouped.setdefault(key, []).append(s)

    clusters: List[OpportunityCluster] = []
    for key, members in grouped.items():
        label = key if not key.startswith("_unclassified_") else "未分类"
        clusters.append(
            OpportunityCluster(
                industry=label,
                style_group=_STYLE_FINANCE if label in _FINANCE_INDUSTRIES else "",
                members=sorted(members, key=lambda s: s.ratio),
            )
        )
    clusters.sort(key=lambda c: (-c.strength, c.members[0].ratio))
    return clusters


def count_independent_opportunities(clusters: List[OpportunityCluster]) -> int:
    """独立机会数：金融三行业合并计 1（共享红利风格因子）。"""
    keys = set()
    for c in clusters:
        keys.add(c.style_group if c.style_group else c.industry)
    return len(keys)


# ---------------------------------------------------------------------------
# 报告生成
# ---------------------------------------------------------------------------


def _fmt_pct(value: Optional[float]) -> str:
    return "-" if value is None or value != value else f"{value * 100:.2f}%"


def _fmt_num(value: Optional[float], digits: int = 2) -> str:
    return "-" if value is None or value != value else f"{value:.{digits}f}"


def _signal_table(signals: List[StockSignal], top_n: int) -> str:
    if not signals:
        return "（无）\n"
    lines = [
        "| 代码 | 名称 | 现价 | MA120 | 位置 | 股息率 | PE | 市值(亿) | 精选 | EY |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in signals[:top_n]:
        ey_cell = "⚠️预警" if s.ey_warning else _fmt_pct(s.ey)
        lines.append(
            f"| {s.code} | {s.name} | {_fmt_num(s.price)} | {_fmt_num(s.ma120)} "
            f"| {_fmt_num(s.ratio, 3)} | {_fmt_pct(s.div_yield)} | {_fmt_num(s.pe, 1)} "
            f"| {_fmt_num(s.mktcap_yi, 0)} | {'✅' if s.plus_selected else ''} | {ey_cell} |"
        )
    if len(signals) > top_n:
        lines.append(f"| ... | 其余 {len(signals) - top_n} 只略（报告默认仅展示前 {top_n}） | | | | | | | | |")
    return "\n".join(lines) + "\n"


def _opportunity_section(clusters: List[OpportunityCluster], top_clusters: int = 10) -> str:
    """买入区按行业簇渲染为"独立机会"视图。"""
    if not clusters:
        return "（无）\n"
    lines: List[str] = []
    finance_present = [c.industry for c in clusters if c.style_group == _STYLE_FINANCE]
    for i, c in enumerate(clusters[:top_clusters], 1):
        style_tag = f"｜{_STYLE_FINANCE}风格" if c.style_group else ""
        lines.append(f"**机会 {i}：{c.industry}簇**（{c.strength} 只触发{style_tag}｜{c.position_hint}）")
        lines.append("")
        lines.append("| 视角 | 代码 | 名称 | 位置 | 股息率 | PE | 精选 | EY |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for label, s in c.candidates:
            ey_cell = "⚠️预警" if s.ey_warning else _fmt_pct(s.ey)
            lines.append(
                f"| {label} | {s.code} | {s.name} | {_fmt_num(s.ratio, 3)} "
                f"| {_fmt_pct(s.div_yield)} | {_fmt_num(s.pe, 1)} "
                f"| {'✅' if s.plus_selected else ''} | {ey_cell} |"
            )
        lines.append("")
    if len(clusters) > top_clusters:
        lines.append(f"（其余 {len(clusters) - top_clusters} 个单只触发的行业簇略）")
        lines.append("")
    if len(finance_present) >= 2:
        lines.append(
            f"⚠️ **金融风格重叠**：{'/'.join(finance_present)} 同日触发--三者 5 年相关性 0.65+，"
            "属同一风格下注，合计持仓建议 ≤2 只"
        )
        lines.append("")
    return "\n".join(lines)


def build_report(result: ScanResult, thresholds: MA120Thresholds, top_n: int = 20) -> str:
    """生成 Markdown 扫描报告。"""
    market = result.market_label
    index_desc = "数据不足"
    if result.index_close is not None and result.index_ma120 is not None:
        index_desc = f"上证 {_fmt_num(result.index_close)} / MA120 {_fmt_num(result.index_ma120)}"

    buy = sorted(result.signals_in_zone(ZONE_BUY), key=lambda s: s.ratio or 9.99)
    near = sorted(result.signals_in_zone(ZONE_NEAR), key=lambda s: s.ratio or 9.99)
    sell = sorted(result.signals_in_zone(ZONE_SELL), key=lambda s: -(s.ratio or 0))
    warn = [s for s in result.signals if s.ey_warning]
    clusters = group_opportunities(result.signals)
    n_opportunities = count_independent_opportunities(clusters)

    lines: List[str] = []
    lines.append("## 📊 MA120 红利选股扫描（点金术）")
    lines.append("")
    lines.append(
        f"**时间**: {result.as_of} | **大盘**: {index_desc}（{market}） | "
        f"**池规模**: {result.pool_size} 只（精选 {result.plus_size}） | "
        f"新进池 {len(result.added)} / 掉出池 {len(result.removed)}"
    )
    lines.append("")
    lines.append(
        f"### 🟢 买入信号区（ratio ≤ {thresholds.buy_ratio:g}，{len(buy)} 只，"
        f"聚合为 **{n_opportunities} 个独立机会**）"
    )
    lines.append("")
    lines.append(_opportunity_section(clusters))
    lines.append(
        f"### 🟡 接近击球区（{thresholds.buy_ratio:g} ~ {thresholds.near_buy_ratio:g}，{len(near)} 只）"
    )
    lines.append("")
    lines.append(_signal_table(near, top_n))
    lines.append(f"### 🔴 卖出信号区（ratio ≥ {thresholds.sell_ratio:g}，{len(sell)} 只）")
    lines.append("")
    lines.append(_signal_table(sell, top_n))
    lines.append(f"### ⚠️ EY 分红缩水预警（池内 EY < {thresholds.ey_warning_min * 100:g}%，{len(warn)} 只）")
    lines.append("")
    lines.append(_signal_table(warn, top_n))
    if result.review_signals:
        lines.append(
            f"### 👁 EY 复核（TTM 股息率 {thresholds.div_yield_scan * 100:g}~"
            f"{thresholds.div_yield_min * 100:g}% 但 EY ≥ {thresholds.ey_review_min * 100:g}%）"
        )
        lines.append("")
        lines.append(_signal_table(result.review_signals, top_n))
    if result.added or result.removed:
        lines.append("### 📋 池成员变动（防幸存者偏差，掉出即需复核持仓）")
        lines.append("")
        for ch in result.added:
            lines.append(f"- ➕ 新进: {ch.code} {ch.name}")
        for ch in result.removed:
            lines.append(f"- ➖ 掉出: {ch.code} {ch.name}（{ch.reason}）")
        lines.append("")
    if result.errors:
        lines.append("### ⚙️ 数据降级说明")
        lines.append("")
        for err in result.errors:
            lines.append(f"- {err}")
        lines.append("")
    lines.append(
        "> 节奏提示（5 年历史实测）：卖出后 84% 在 3 天内出现异行业新机会；"
        "单笔预期持仓中位约 145 天（季度级策略，选错簇一锁一两个季度）。"
        "口径：股息率为 TTM 已实施分红；PE 为新浪快照口径；ROE 为最新年报；"
        "EY=预期EPS×近3年会计年度平均派息率÷现价。信号收盘价确认、次日开盘执行。"
        "已知失效场景：单边趋势下跌死等卖出线、财报变脸需次日复核；详见 docs/ma120-screener.md。"
        "本报告由策略工具生成，不构成投资建议。"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 状态持久化
# ---------------------------------------------------------------------------


def load_pool_state(state_path: Path) -> Set[str]:
    """加载上次扫描的池成员；文件缺失或损坏时返回空集。"""
    try:
        if not state_path.exists():
            return set()
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return {str(c) for c in data.get("pool", [])}
    except Exception as exc:
        logger.warning("MA120 池状态加载失败(%s)，按空状态处理: %s", state_path, exc)
        return set()


def save_pool_state(state_path: Path, pool_codes: Sequence[str]) -> None:
    """保存本次扫描的池成员。"""
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "as_of": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "pool": sorted(pool_codes),
        }
        state_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception as exc:
        logger.warning("MA120 池状态保存失败(%s): %s", state_path, exc)


def save_report_file(state_path: Path, report_text: str) -> None:
    """将扫描报告落盘到状态文件同目录（data/ma120_scan_report.md），供 Web/API 复用。"""
    try:
        report_path = state_path.parent / "ma120_scan_report.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_text, encoding="utf-8")
    except Exception as exc:
        logger.warning("MA120 扫描报告保存失败: %s", exc)


# ---------------------------------------------------------------------------
# 编排
# ---------------------------------------------------------------------------


def _build_report_periods(today: date) -> List[str]:
    """构造分红事件报告期：近 4 个年度期 + 近 3 个中期期（去重保序）。

    年度期用于派息率历史与预期 EPS；中期期用于 TTM 窗口和会计年度分红总额聚合
    （近 3 个会计年度的派息率需要对应年度的中期事件）。
    """
    annual = [f"{y}1231" for y in range(today.year - 3, today.year + 1)]
    interim = [f"{today.year - 2}0630", f"{today.year - 1}0630", f"{today.year}0630"]
    seen: Set[str] = set()
    periods: List[str] = []
    for p in annual + interim:
        if p not in seen:
            seen.add(p)
            periods.append(p)
    return periods


def _fetch_kline_metric(code: str) -> Tuple[str, Optional[float], Optional[float]]:
    """拉取单只股票日线并计算（code, ma120, 最新收盘价）。

    日线数据陈旧（最新交易日距今天超过 15 个自然日，视为停牌/数据中断）时
    返回 (code, None, None)，区域按"数据不足"处理（spec §2.1 停牌跳过并记录）。
    """
    import time as _time

    from data_provider import market_snapshot

    _time.sleep(_KLINE_WORKER_SLEEP_SECONDS)
    daily = market_snapshot.fetch_daily_close(code)
    if daily is None or daily.empty:
        return code, None, None
    last_date = daily["date"].iloc[-1]
    if (date.today() - last_date).days > _KLINE_STALE_DAYS:
        logger.info("日线数据陈旧视为停牌(code=%s, last=%s)", code, last_date)
        return code, None, None
    closes = daily["close"].tolist()
    ma120 = compute_ma120(closes)
    last_close = float(closes[-1]) if closes else None
    return code, ma120, last_close


def run_ma120_scan(
    config=None,
    send_notification: bool = True,
    notifier=None,
    state_path: Optional[Path] = None,
    top_n: int = 20,
    dry_run: bool = False,
) -> Optional[ScanResult]:
    """执行一次完整的 MA120 红利选股扫描。

    Args:
        config: Config 实例，缺省时使用单例
        send_notification: 是否推送通知
        notifier: 可注入的通知服务（测试用），缺省时按需构造 NotificationService
        state_path: 池状态文件路径，缺省 data/ma120_scan_state.json
        top_n: 报告各分区展示的行数上限
        dry_run: 干跑模式，不落盘状态/报告、不推送通知（对齐全局 --dry-run 语义）

    Returns:
        ScanResult；全市场快照或分红事件全部拉取失败时返回 None
    """
    from data_provider import market_snapshot

    if config is None:
        from src.config import get_config

        config = get_config()
    thresholds = MA120Thresholds.from_config(config)
    today = date.today()
    result = ScanResult(as_of=datetime.now().strftime("%Y-%m-%d %H:%M"))
    if state_path is None:
        state_path = _DEFAULT_STATE_PATH

    # 1. 全市场快照（必需，失败即中止）
    try:
        snapshot = market_snapshot.fetch_market_snapshot()
    except Exception as exc:
        logger.error("MA120 扫描中止：全市场快照失败: %s", exc)
        return None

    # 2. 分红事件（全部报告期失败即中止；部分失败降级并跳过池变动对比）
    try:
        events, failed_periods = market_snapshot.fetch_dividend_events(
            _build_report_periods(today)
        )
    except Exception as exc:
        logger.error("MA120 扫描中止：分红事件拉取失败: %s", exc)
        return None
    partial_dividend_data = bool(failed_periods)
    if partial_dividend_data:
        msg = (
            f"分红事件部分报告期拉取失败（{', '.join(failed_periods)}），"
            "TTM 股息率可能偏低：本次跳过池变动对比与状态保存，防止产生虚假掉池记录"
        )
        logger.warning(msg)
        result.errors.append(msg)

    # 3. 年度业绩（可选降级：缺 ROE 时精选标签不可用）
    annual_period = f"{today.year - 1}1231"
    indicator: Optional[pd.DataFrame] = None
    try:
        indicator = market_snapshot.fetch_annual_indicator(annual_period)
    except Exception as exc:
        msg = f"年度业绩报表拉取失败，精选标签降级: {exc}"
        logger.warning(msg)
        result.errors.append(msg)

    roe_map: Dict[str, Optional[float]] = {}
    eps_map: Dict[str, Optional[float]] = {}
    industry_map: Dict[str, str] = {}
    if indicator is not None and not indicator.empty:
        roe_map = dict(zip(indicator["code"], indicator["roe"]))
        eps_map = dict(zip(indicator["code"], indicator["eps"]))
        industry_map = {
            str(c): (str(i) if i and str(i) != "nan" else _INDUSTRY_UNKNOWN)
            for c, i in zip(indicator["code"], indicator.get("industry", pd.Series(dtype=str)))
        }

    # 4. 基本面闸门
    ttm_dps = compute_ttm_dps(events, today)
    pool_df, scan_df = build_universe(snapshot, ttm_dps, thresholds)
    logger.info(
        "基本面闸门完成: 池 %d 只, 复核带 %d 只", len(pool_df), len(scan_df)
    )

    # 5. MA120 逐股计算（并发受限 + 失败降级）
    pool_codes = pool_df["code"].tolist()
    ma_map: Dict[str, Optional[float]] = {}
    close_map: Dict[str, Optional[float]] = {}
    with ThreadPoolExecutor(max_workers=_MAX_KLINE_WORKERS) as executor:
        futures = {
            executor.submit(_fetch_kline_metric, code): code for code in pool_codes
        }
        for future in as_completed(futures):
            code = futures[future]
            try:
                _, ma120, last_close = future.result()
            except Exception as exc:
                logger.warning("MA120 计算异常(code=%s): %s", code, exc)
                ma120, last_close = None, None
            ma_map[code] = ma120
            close_map[code] = last_close

    failed_kline = [c for c in pool_codes if ma_map.get(c) is None]
    if failed_kline:
        result.errors.append(
            f"{len(failed_kline)} 只日线数据不足（新上市或拉取失败），区域标记为数据不足"
        )

    # 6. 组装信号（含 EY / 精选标注）
    # EY 派息率按会计年度聚合，需同时传入中期与年度已实施事件
    impl_events = events[
        events["progress"].astype(str).str.contains("实施", na=False)
    ].copy()
    events_by_code: Dict[str, pd.DataFrame] = {
        code: frame for code, frame in impl_events.groupby("code")
    }

    signals: List[StockSignal] = []
    for _, row in pool_df.iterrows():
        code = str(row["code"])
        price = close_map.get(code) or float(row["price"])
        ratio = (price / ma_map[code]) if ma_map.get(code) else None
        div_yield = row["div_yield"]
        roe = roe_map.get(code)
        ey = compute_ey(events_by_code.get(code, pd.DataFrame()), eps_map.get(code), price)
        signals.append(
            StockSignal(
                code=code,
                name=str(row["name"]),
                industry=industry_map.get(code, _INDUSTRY_UNKNOWN),
                price=price,
                pe=row["pe"],
                pb=row["pb"],
                mktcap_yi=row["mktcap_yi"],
                div_yield=float(div_yield) if pd.notna(div_yield) else None,
                ttm_dps=row["ttm_dps"],
                roe=float(roe) if roe is not None and pd.notna(roe) else None,
                ma120=ma_map.get(code),
                ratio=ratio,
                zone=classify_ratio(ratio, thresholds),
                plus_selected=is_plus_selected(
                    float(div_yield) if pd.notna(div_yield) else None,
                    row["mktcap_yi"],
                    float(roe) if roe is not None and pd.notna(roe) else None,
                    thresholds,
                ),
                ey=ey,
                ey_warning=ey is not None and ey < thresholds.ey_warning_min,
            )
        )

    # 7. 复核带信号（👁：TTM 股息率差一口气但 EY 达标）
    review_signals: List[StockSignal] = []
    for _, row in scan_df.iterrows():
        code = str(row["code"])
        ey = compute_ey(events_by_code.get(code, pd.DataFrame()), eps_map.get(code), row["price"])
        if ey is not None and ey >= thresholds.ey_review_min:
            review_signals.append(
                StockSignal(
                    code=code,
                    name=str(row["name"]),
                    price=float(row["price"]),
                    pe=row["pe"],
                    pb=row["pb"],
                    mktcap_yi=row["mktcap_yi"],
                    div_yield=float(row["div_yield"]),
                    ey=ey,
                    ey_review=True,
                )
            )

    # 8. 大盘标签（可选降级）
    index_daily = None
    try:
        index_daily = market_snapshot.fetch_index_daily_close()
    except Exception as exc:
        logger.warning("指数日线拉取失败，大盘标签降级: %s", exc)
    index_close = index_ma120 = None
    market_label = MARKET_LABEL_UNKNOWN
    if index_daily is not None and not index_daily.empty:
        closes = index_daily["close"].tolist()
        index_ma120 = compute_ma120(closes)
        index_close = float(closes[-1]) if closes else None
        if index_close is not None and index_ma120 is not None:
            market_label = (
                MARKET_LABEL_ABOVE if index_close > index_ma120 else MARKET_LABEL_BELOW
            )

    # 9. 池成员变动（防幸存者偏差；数据不完整或干跑时跳过，防止虚假掉池与状态污染）
    curr_pool = set(pool_codes)
    if dry_run:
        logger.info("dry_run 模式：跳过池状态读写与对比")
    elif not partial_dividend_data:
        prev_pool = load_pool_state(state_path)
        added_codes, removed_codes = diff_pool(prev_pool, curr_pool)
        merged_all = snapshot.copy()
        merged_all["ttm_dps"] = merged_all["code"].map(ttm_dps)
        merged_all["div_yield"] = merged_all["ttm_dps"] / merged_all["price"]
        removed_rows = merged_all[merged_all["code"].isin(removed_codes)]
        removed_lookup = {str(r["code"]): r for _, r in removed_rows.iterrows()}

        for code in sorted(added_codes):
            row = pool_df[pool_df["code"] == code]
            name = str(row.iloc[0]["name"]) if not row.empty else code
            result.added.append(PoolChange(code=code, name=name, reason="新满足全部闸门"))
        for code in sorted(removed_codes):
            row = removed_lookup.get(code)
            if row is None:
                result.removed.append(PoolChange(code=code, name=code, reason="已退市/停牌或快照缺失"))
            else:
                reasons = "、".join(gate_failure_reasons(row, thresholds))
                result.removed.append(PoolChange(code=code, name=str(row["name"]), reason=reasons))

    # 10. 汇总 + 状态保存 + 报告
    result.signals = signals
    result.review_signals = sorted(review_signals, key=lambda s: -(s.ey or 0))
    result.market_label = market_label
    result.index_close = index_close
    result.index_ma120 = index_ma120
    result.pool_size = len(pool_df)
    result.plus_size = sum(1 for s in signals if s.plus_selected)
    if not dry_run and not partial_dividend_data:
        save_pool_state(state_path, pool_codes)
    result.report_text = build_report(result, thresholds, top_n=top_n)
    if not dry_run:
        save_report_file(state_path, result.report_text)

    # 11. 通知推送（失败不阻断；dry_run 不推送）
    if send_notification and not dry_run:
        try:
            if notifier is None:
                from src.notification import NotificationService

                notifier = NotificationService()
            ok = notifier.send(result.report_text)
            if not ok:
                logger.warning("MA120 扫描报告推送失败（所有渠道未成功）")
        except Exception as exc:
            logger.warning("MA120 扫描报告推送异常: %s", exc)

    logger.info(
        "MA120 扫描完成: 池 %d 只（精选 %d）, 买入区 %d, 接近区 %d, 卖出区 %d, EY预警 %d",
        result.pool_size,
        result.plus_size,
        len(result.signals_in_zone(ZONE_BUY)),
        len(result.signals_in_zone(ZONE_NEAR)),
        len(result.signals_in_zone(ZONE_SELL)),
        len([s for s in signals if s.ey_warning]),
    )
    return result
