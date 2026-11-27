"""长跌右转 v3.0 — 长期下跌末端 + 右侧转折确认 + 脉冲转趋势评分卡。

形态定义 (三段时间轴):
  1) 长跌段: 距 60 日高点回撤达到阈值, 且收盘贴近 60 日低点, 收盘仍在 MA20 之下。
  2) 右转确认: 站上 MA5, 当日收涨, 量比放大, 收盘位于当日振幅上半区。
  3) 评分卡: 量能、收盘强度、当日涨幅、成交额放大四维加权, 用于同日多标的排序。

右侧转折不是"拄底", 入场发生在长跌结构被破坏之后, 因此止损以 MA10 与固定百分比双轨执行。
"""

import numpy as np

from app.backtest.matrix import MarketDataMatrix, SignalMatrix, make_signal_matrix, matrix_feature

META = {
    "id": "long_fall_right_turn",
    "name": "长跌右转",
    "description": "长跌末端 + 右侧转折确认, 脉冲转趋势评分卡排序",
    "tags": ["形态", "反转", "右侧", "v3"],
    "asset_types": ["stock", "etf"],
    "timeframes": ["1d"],
    "params": [
        {
            "id": "drawdown_min",
            "label": "距60日高点最小回撤",
            "type": "float",
            "default": 0.30,
            "min": 0.10,
            "max": 0.70,
            "step": 0.05,
        },
        {
            "id": "near_low_max",
            "label": "距60日低点最大距离",
            "type": "float",
            "default": 0.06,
            "min": 0.01,
            "max": 0.30,
            "step": 0.01,
        },
        {
            "id": "vol_ratio_min",
            "label": "最低量比(5日)",
            "type": "float",
            "default": 1.2,
            "min": 0.5,
            "max": 5.0,
            "step": 0.1,
        },
        {
            "id": "close_pos_min",
            "label": "最低收盘位置",
            "type": "float",
            "default": 0.50,
            "min": 0.10,
            "max": 1.0,
            "step": 0.05,
        },
        {
            "id": "require_below_ma20",
            "label": "要求仍在MA20下方",
            "type": "bool",
            "default": True,
        },
        {
            "id": "require_above_ma5",
            "label": "要求站上MA5",
            "type": "bool",
            "default": True,
        },
    ],
    # 评分卡四维: 量能 / 收盘强度 / 当日脉冲 / 成交额放大, 均为"越大越好"方向
    "scoring": {
        "vol_ratio_5d": 0.35,
        "close_position": 0.30,
        "change_pct": 0.20,
        "amount_ratio_5d": 0.15,
    },
    "order_by": "score",
    "descending": True,
    "limit": 100,
}

EXECUTION_BACKEND = "matrix_native"
ENTRY_SIGNALS = ["signal_long_fall_right_turn_entry"]
EXIT_SIGNALS = ["signal_long_fall_right_turn_exit"]
STOP_LOSS = -0.07
MAX_HOLD_DAYS = 20


class LongFallRightTurnMatrixStrategy:
    def required_fields(self) -> frozenset[str]:
        return frozenset({"close", "high", "low", "volume", "amount"})

    def required_warmup_bars(self, params: dict) -> int:
        del params
        return 120

    def compute_signals(self, market: MarketDataMatrix, params: dict) -> SignalMatrix:
        close = market.close
        ma5 = matrix_feature(market, "ma5")
        ma10 = matrix_feature(market, "ma10")
        ma20 = matrix_feature(market, "ma20")
        dd_from_high = matrix_feature(market, "distance_to_high_60d")  # 负数
        dist_from_low = matrix_feature(market, "distance_from_low_60d")  # 正数
        vol_ratio = matrix_feature(market, "vol_ratio_5d")
        close_pos = matrix_feature(market, "close_position")
        change_pct = matrix_feature(market, "change_pct")

        # 长跌段: 回撤够深 + 贴近 60 日低点 + (可选) 仍在 MA20 之下
        long_fall = -dd_from_high >= float(params.get("drawdown_min", 0.30))
        long_fall &= dist_from_low <= float(params.get("near_low_max", 0.06))
        if params.get("require_below_ma20", True):
            long_fall &= close < ma20

        # 右侧转折: 站上 MA5 + 收涨 + 放量 + 收盘在上半区
        turn_right = close > 0
        if params.get("require_above_ma5", True):
            turn_right &= close > ma5
        turn_right &= change_pct > 0
        turn_right &= vol_ratio >= float(params.get("vol_ratio_min", 1.2))
        turn_right &= close_pos >= float(params.get("close_pos_min", 0.50))

        entry = long_fall & turn_right
        exit_ = close < ma10  # 跌破 10 日线视为右转失败

        return make_signal_matrix(
            market.shape,
            entry=entry.astype(np.uint8),
            exit=exit_.astype(np.uint8),
            entry_signal_code=np.where(entry, 0, -1).astype(np.int16),
            exit_signal_code=np.where(exit_, 0, -1).astype(np.int16),
            entry_signal_ids=("signal_long_fall_right_turn_entry",),
            exit_signal_ids=("signal_long_fall_right_turn_exit",),
        )


MATRIX_STRATEGY = LongFallRightTurnMatrixStrategy()
