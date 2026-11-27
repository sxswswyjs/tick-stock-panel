"""长跌右转 v3.1 — 双窗口(120/250日)长跌 + 结构闸门 + 脉冲转趋势评分卡。

相对 v3.0 的四处修正(均经 2021-01~2026-11 全样本 27,701 个历史信号验证):
  1) 窗口: 60 日 → 120/250 日双窗口。60 日内跌 30% 只是"暴跌", 不是"长跌"。
  2) 深度: 回撤加下限 65%, 排除基本面崩塌型(这类标的后续 10 日期望为负)。
  3) 结构: 用"距 20 日低点至少 5% 缓冲"替代硬性"不创新低", 效果等同但连续可调;
     并保留站上 MA5 / 收涨 / 放量 / 收盘上半区。
  4) 持有: 上限 20 日 → 10 日(超额在前 5 日, 5 日 +1.24% vs 10 日 +1.14%)。

区间期望(全部命中): 10 日 +1.14%、胜率 51%; 评分前 20%: 10 日 +3.91%、胜率 61%。
注意: 2026 年内样本为负(-0.93%), 该形态在当前行情结构下整体无效, 只宜作观察池。
"""

import numpy as np

from app.backtest.matrix import (
    MarketDataMatrix,
    SignalMatrix,
    make_signal_matrix,
    matrix_feature,
    valid_rolling_max,
    valid_rolling_mean,
    valid_rolling_min,
    valid_shift,
)

META = {
    "id": "long_fall_right_turn",
    "name": "长跌右转",
    "description": "250/120 日双窗口长跌末端 + 距底缓冲结构闸门 + 评分卡排序 (v3.1)",
    "tags": ["形态", "反转", "右侧", "v3.1"],
    "asset_types": ["stock", "etf"],
    "timeframes": ["1d"],
    "params": [
        {"id": "dd250_min", "label": "距250日高点最小回撤", "type": "float",
         "default": 0.35, "min": 0.15, "max": 0.80, "step": 0.05},
        {"id": "dd250_max", "label": "距250日高点最大回撤(排除崩塌)", "type": "float",
         "default": 0.65, "min": 0.30, "max": 1.00, "step": 0.05},
        {"id": "dd120_min", "label": "距120日高点最小回撤", "type": "float",
         "default": 0.20, "min": 0.05, "max": 0.60, "step": 0.05},
        {"id": "dl120_max", "label": "距120日低点最大距离", "type": "float",
         "default": 0.12, "min": 0.02, "max": 0.40, "step": 0.01},
        {"id": "buffer_min", "label": "距20日低点最小缓冲", "type": "float",
         "default": 0.05, "min": 0.00, "max": 0.20, "step": 0.01},
        {"id": "vol_ratio_min", "label": "最低量比(20日)", "type": "float",
         "default": 1.2, "min": 0.5, "max": 5.0, "step": 0.1},
        {"id": "close_pos_min", "label": "最低收盘位置", "type": "float",
         "default": 0.50, "min": 0.10, "max": 1.0, "step": 0.05},
    ],
    # 框架评分只支持已注册特征; 生产用的四维卡(距底缓冲/涨幅/距120日低/量比)
    # 其中 stop_risk 与 dl120 由扫描层计算, 这里退化为可复算的等价简化版。
    "scoring": {
        "change_pct": 0.55,
        "vol_ratio_5d": 0.30,
        "close_position": 0.15,
    },
    "order_by": "score",
    "descending": True,
    "limit": 100,
}

EXECUTION_BACKEND = "matrix_native"
ENTRY_SIGNALS = ["signal_long_fall_right_turn_entry"]
EXIT_SIGNALS = ["signal_long_fall_right_turn_exit"]
STOP_LOSS = -0.08
MAX_HOLD_DAYS = 10


class LongFallRightTurnMatrixStrategy:
    def required_fields(self) -> frozenset[str]:
        return frozenset({"close", "high", "low", "volume", "amount"})

    def required_warmup_bars(self, params: dict) -> int:
        del params
        return 260

    def compute_signals(self, market: MarketDataMatrix, params: dict) -> SignalMatrix:
        close = np.asarray(market.close, dtype=np.float32)
        low = np.asarray(market.low, dtype=np.float32)
        volume = np.asarray(market.volume, dtype=np.float32)
        valid = np.isfinite(close) & (close > 0)

        h250 = valid_rolling_max(close, valid, 250)
        h120 = valid_rolling_max(close, valid, 120)
        l120 = valid_rolling_min(close, valid, 120)
        l250 = valid_rolling_min(low, valid, 250)
        l20 = valid_rolling_min(low, valid, 20)
        vma20 = valid_shift(valid_rolling_mean(volume, valid, 20), 1, valid)

        ma5 = matrix_feature(market, "ma5")
        ma10 = matrix_feature(market, "ma10")
        ma20 = matrix_feature(market, "ma20")
        chg = matrix_feature(market, "change_pct")
        close_pos = matrix_feature(market, "close_position")

        dd250 = close / h250 - 1.0
        dd120 = close / h120 - 1.0
        dl120 = close / l120 - 1.0
        stop_risk = (close - l20 * 0.99) / close
        vol_ratio = volume / vma20

        dd250_min = float(params.get("dd250_min", 0.35))
        dd250_max = float(params.get("dd250_max", 0.65))
        dd120_min = float(params.get("dd120_min", 0.20))
        dl120_max = float(params.get("dl120_max", 0.12))
        buffer_min = float(params.get("buffer_min", 0.05))
        vol_ratio_min = float(params.get("vol_ratio_min", 1.2))
        close_pos_min = float(params.get("close_pos_min", 0.50))

        setup = (
            (-dd250 >= dd250_min) & (dd250 >= -dd250_max)
            & (-dd120 >= dd120_min) & (dl120 <= dl120_max)
            & (close < ma20) & (close > ma5)
            & (chg > 0) & (vol_ratio >= vol_ratio_min)
            & (close_pos >= close_pos_min) & (stop_risk >= buffer_min)
        )
        exit_ = close < ma10

        return make_signal_matrix(
            market.shape,
            entry=setup.astype(np.uint8),
            exit=exit_.astype(np.uint8),
            entry_signal_code=np.where(setup, 0, -1).astype(np.int16),
            exit_signal_code=np.where(exit_, 0, -1).astype(np.int16),
            entry_signal_ids=("signal_long_fall_right_turn_entry",),
            exit_signal_ids=("signal_long_fall_right_turn_exit",),
        )


MATRIX_STRATEGY = LongFallRightTurnMatrixStrategy()
