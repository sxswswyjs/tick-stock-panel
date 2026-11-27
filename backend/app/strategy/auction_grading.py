"""集合竞价 R0 / R1 / R2 分级 (v3.0)。

分级不是给"涨幅"打分, 而是判断竞价阶段**买盘是否真实留存**:
  - `auction_pct`        竞价涨幅 (竞价价 / 昨收 - 1)
  - `auction_unmatched`  未匹配量(手), **正数=买方剩余**, 负数=卖方剩余
  - `auction_volume`     竞价成交量(手)
  - `auction_volume_ratio` 竞价量能比
  - `auction_yesterday_ratio_pct` 相对昨日同期量比, 衡量情绪延续

R2 = 强势承接: 高开 + 买方剩余 + 量能放大。可打板/追强。
R1 = 正常承接: 微幅高开 + 卖方剩余不显著。观察, 等开盘后确认。
R0 = 弱承接: 低开, 或买方剩余消失 / 卖方剩余超过竞价量的一定比例。放弃。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

DEFAULT_PARAMS: dict[str, float] = {
    "r2_pct_min": 3.0,          # R2 要求竞价涨幅下限(%)
    "r2_pct_strong": 5.0,       # 涨幅达此值时可放宽量能要求
    "vol_ratio_min": 1.2,       # R2 要求的竞价量能比
    "r1_pct_min": 0.0,          # R1 涨幅下限(%)
    "r1_pct_max": 3.0,          # R1 涨幅上限(%)
    "weak_unmatched_ratio": 0.15,  # 卖方剩余 / 竞价量 超过此比例判为弱承接
}


@dataclass
class AuctionGrade:
    level: str                 # R0 / R1 / R2
    score: float               # 0-100, 同日横向排序用
    reasons: list[str] = field(default_factory=list)
    auction_pct: float = 0.0
    unmatched_ratio: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _f(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def grade_auction(row: dict, params: dict[str, float] | None = None) -> AuctionGrade:
    """按竞价快照行 (fuyao auction/snapshot 的 item) 输出 R0/R1/R2 分级。

    row 至少包含 auction_pct / auction_unmatched / auction_volume;
    其余字段缺省按 0 处理, 不会报错 (便于历史回放与缺字段降级)。
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    pct = _f(row.get("auction_pct"))
    unmatched = _f(row.get("auction_unmatched"))
    volume = _f(row.get("auction_volume"))
    vol_ratio = _f(row.get("auction_volume_ratio"))
    y_ratio = _f(row.get("auction_yesterday_ratio_pct"))

    unmatched_ratio = unmatched / volume if volume > 0 else 0.0
    reasons: list[str] = []

    # 卖方剩余占比过高 → 无条件弱承接
    if unmatched < 0 and -unmatched_ratio >= p["weak_unmatched_ratio"]:
        level = "R0"
        reasons.append(f"卖方剩余占竞价量 {-unmatched_ratio:.1%}, 承接不足")
    elif pct < p["r1_pct_min"]:
        level = "R0"
        reasons.append(f"竞价低开 {pct:.2f}%")
    elif pct >= p["r2_pct_min"] and unmatched >= 0 and vol_ratio >= p["vol_ratio_min"]:
        level = "R2"
        reasons.append(f"高开 {pct:.2f}% + 买方剩余 + 量比 {vol_ratio:.2f}")
    elif pct >= p["r2_pct_strong"] and unmatched > 0:
        level = "R2"
        reasons.append(f"强势高开 {pct:.2f}% 且买方剩余留存")
    elif pct >= p["r2_pct_min"] and unmatched < 0:
        level = "R1"
        reasons.append(f"高开 {pct:.2f}% 但存在卖方剩余, 降级观察")
    else:
        level = "R1"
        reasons.append(f"竞价 {pct:.2f}% 幅度在 R1 区间")

    if y_ratio and y_ratio >= 1.5:
        reasons.append(f"相对昨日同期量比 {y_ratio:.2f}, 情绪延续")

    # 评分: 涨幅 40 + 买方剩余 30 + 量能 20 + 情绪 10
    pct_score = min(max(pct, 0.0), 10.0) / 10.0 * 40.0
    unmatched_score = min(max(unmatched_ratio, 0.0), 1.0) * 30.0
    vol_score = min(max(vol_ratio, 0.0), 3.0) / 3.0 * 20.0
    y_score = min(max(y_ratio, 0.0), 3.0) / 3.0 * 10.0
    score = round(pct_score + unmatched_score + vol_score + y_score, 2)

    return AuctionGrade(
        level=level,
        score=score,
        reasons=reasons,
        auction_pct=round(pct, 4),
        unmatched_ratio=round(unmatched_ratio, 4),
    )


def grade_batch(rows: list[dict], params: dict[str, float] | None = None) -> list[dict]:
    """批量分级, 返回按 score 降序的行 (保留原始字段)。"""
    out = []
    for row in rows:
        grade = grade_auction(row, params).to_dict()
        out.append({**row, "r_level": grade["level"], "r_score": grade["score"],
                    "r_reasons": grade["reasons"], "unmatched_ratio": grade["unmatched_ratio"]})
    out.sort(key=lambda r: (r["r_level"], r["r_score"]), reverse=True)
    return out
