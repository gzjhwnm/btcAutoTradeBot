"""
core.signal_generator - 信号生成器

综合技术面、情绪面、宏观面生成交易信号。
支持多周期共振分析，输出综合评分和交易决策。
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


class SignalGenerator:
    """信号生成器 - 综合技术面+情绪面+宏观面生成交易信号。"""

    def __init__(self, config: dict) -> None:
        """初始化信号生成器。

        Args:
            config: 配置字典，包含 signal_threshold 等参数。
        """
        self.config = config
        self.signal_threshold: float = config.get("signal_threshold", 8)
        self.signal_reversal_threshold: float = config.get(
            "signal_reversal_threshold", 5
        )

    def generate_technical_score(self, df: pd.DataFrame) -> dict:
        """技术面评分，范围 -10 到 +10。

        基于 EMA 排列、MACD、ADX、RSI、布林带、成交量、SuperTrend、Squeeze 等指标打分。

        Args:
            df: 包含技术指标列的 DataFrame（由 DataFeed.get_all_indicators 生成）。

        Returns:
            {score: float, signals: list[str], indicators: dict}
        """
        try:
            if df.empty or len(df) < 2:
                return {
                    "score": 0.0,
                    "signals": ["数据不足，无法评分"],
                    "indicators": {},
                }

            last = df.iloc[-1]
            prev = df.iloc[-2]
            score = 0.0
            signals: list[str] = []
            indicators: dict = {}

            price = float(last.get("close", 0))
            indicators["price"] = price

            # ---- EMA 排列 (权重2) ----
            ema_f = last.get("ema_f")
            ema_m = last.get("ema_m")
            ema_s = last.get("ema_s")
            if ema_f is not None and ema_m is not None and ema_s is not None:
                if ema_f > ema_m > ema_s:
                    score += 2
                    signals.append("EMA多头排列(+2)")
                elif ema_f < ema_m < ema_s:
                    score -= 2
                    signals.append("EMA空头排列(-2)")
                indicators["ema_f"] = round(float(ema_f), 2)
                indicators["ema_m"] = round(float(ema_m), 2)
                indicators["ema_s"] = round(float(ema_s), 2)

            # ---- MACD (权重1~2) ----
            macd_val = last.get("macd")
            macd_signal = last.get("macd_signal")
            macd_hist = last.get("macd_hist")
            macd_cross = last.get("macd_cross")
            if macd_val is not None and macd_signal is not None:
                if macd_val > macd_signal and (macd_hist is not None and macd_hist > 0):
                    # 检测金叉
                    prev_hist = prev.get("macd_hist", 0)
                    if prev_hist is not None and prev_hist <= 0:
                        score += 2
                        signals.append("MACD金叉(+2)")
                    else:
                        score += 1
                        signals.append("MACD多头(+1)")
                elif macd_val < macd_signal and (
                    macd_hist is not None and macd_hist < 0
                ):
                    prev_hist = prev.get("macd_hist", 0)
                    if prev_hist is not None and prev_hist >= 0:
                        score -= 2
                        signals.append("MACD死叉(-2)")
                    else:
                        score -= 1
                        signals.append("MACD空头(-1)")
                if macd_hist is not None:
                    indicators["macd_hist"] = round(float(macd_hist), 4)

            # ---- ADX 趋势强度 (权重1~2) ----
            adx_val = last.get("adx")
            plus_di = last.get("plus_di")
            minus_di = last.get("minus_di")
            if adx_val is not None and not pd.isna(adx_val):
                adx_float = float(adx_val)
                if adx_float > 30:
                    if plus_di is not None and minus_di is not None:
                        if plus_di > minus_di:
                            score += 2
                            signals.append(f"强上升趋势ADX={adx_float:.0f}(+2)")
                        else:
                            score -= 2
                            signals.append(f"强下降趋势ADX={adx_float:.0f}(-2)")
                elif adx_float < 15:
                    score -= 1
                    signals.append(f"无趋势ADX={adx_float:.0f}(-1)")
                indicators["adx"] = round(adx_float, 1)

            # ---- RSI (权重1~2) ----
            rsi_val = last.get("rsi")
            if rsi_val is not None and not pd.isna(rsi_val):
                rsi_float = float(rsi_val)
                if rsi_float < 25:
                    score += 2
                    signals.append(f"RSI超卖{rsi_float:.0f}(+2)")
                elif rsi_float < 35:
                    score += 1
                    signals.append(f"RSI偏低{rsi_float:.0f}(+1)")
                elif rsi_float > 75:
                    score -= 2
                    signals.append(f"RSI超买{rsi_float:.0f}(-2)")
                elif rsi_float > 65:
                    score -= 1
                    signals.append(f"RSI偏高{rsi_float:.0f}(-1)")
                indicators["rsi"] = round(rsi_float, 1)

            # ---- 布林带 (权重1) ----
            bb_upper = last.get("bb_upper")
            bb_lower = last.get("bb_lower")
            if bb_upper is not None and bb_lower is not None and price > 0:
                if price < bb_lower:
                    score += 1
                    signals.append("触及布林下轨(+1)")
                elif price > bb_upper:
                    score -= 1
                    signals.append("触及布林上轨(-1)")
                indicators["bb_upper"] = round(float(bb_upper), 2)
                indicators["bb_lower"] = round(float(bb_lower), 2)

            # ---- 成交量 (权重1) ----
            vol_ratio = last.get("vol_ratio")
            if vol_ratio is not None and not pd.isna(vol_ratio):
                vr = float(vol_ratio)
                if vr > 1.5:
                    score += 1
                    signals.append(f"放量{vr:.1f}倍(+1)")
                elif vr < 0.5:
                    score -= 1
                    signals.append(f"缩量{vr:.1f}倍(-1)")
                indicators["vol_ratio"] = round(vr, 2)

            # ---- 价格突破EMA (权重1) ----
            ema_f_val = last.get("ema_f")
            if ema_f_val is not None and price > 0:
                prev_close = float(prev.get("close", 0))
                if price > ema_f_val and prev_close <= ema_f_val:
                    score += 1
                    signals.append("价格突破EMA9(+1)")
                elif price < ema_f_val and prev_close >= ema_f_val:
                    score -= 1
                    signals.append("价格跌破EMA9(-1)")

            # ---- SuperTrend (权重1) ----
            st_direction = last.get("st_direction")
            if st_direction is not None and not pd.isna(st_direction):
                if st_direction == 1:
                    score += 1
                    signals.append("SuperTrend多头(+1)")
                elif st_direction == -1:
                    score -= 1
                    signals.append("SuperTrend空头(-1)")

            # ---- Squeeze 挤压 (权重0.5) ----
            squeeze_val = last.get("squeeze")
            if squeeze_val is not None and squeeze_val is True:
                score -= 0.5
                signals.append("Squeeze挤压中(-0.5蓄力)")

            # ---- ATR ----
            atr_val = last.get("atr")
            if atr_val is not None and not pd.isna(atr_val):
                indicators["atr"] = round(float(atr_val), 2)

            # 限制范围
            score = max(-10.0, min(10.0, score))

            return {
                "score": score,
                "signals": signals,
                "indicators": indicators,
            }
        except Exception as e:
            log.error(f"技术面评分失败: {e}")
            return {
                "score": 0.0,
                "signals": [f"技术分析失败: {e}"],
                "indicators": {},
            }

    def generate_multi_tf_score(
        self, multi_tf: dict[str, pd.DataFrame]
    ) -> dict:
        """多周期共振评分。

        - 4h 定大方向（权重2）
        - 1h 确认中期趋势（权重1.5）
        - 15m 精确触发（权重1）
        - 各周期分别计算技术评分
        - 方向一致时权重翻倍，矛盾时不开仓

        Args:
            multi_tf: 多周期数据字典 {'15m': df, '1h': df, '4h': df}。

        Returns:
            {score: float, signals: list[str], tf_details: dict}
        """
        try:
            weights = {"4h": 2.0, "1h": 1.5, "15m": 1.0}
            tf_scores: dict[str, float] = {}
            tf_signals: dict[str, list[str]] = {}
            total_score = 0.0
            all_signals: list[str] = []
            directions: list[int] = []

            for tf, weight in weights.items():
                df = multi_tf.get(tf)
                if df is None or df.empty:
                    tf_scores[tf] = 0.0
                    tf_signals[tf] = [f"{tf}数据为空"]
                    continue

                # 对每个周期计算技术评分
                result = self.generate_technical_score(df)
                raw_score = result["score"]
                tf_scores[tf] = raw_score
                tf_signals[tf] = result["signals"]

                # 记录方向
                if raw_score > 1:
                    directions.append(1)
                elif raw_score < -1:
                    directions.append(-1)
                else:
                    directions.append(0)

                all_signals.append(f"[{tf}] 评分:{raw_score:+.1f}")

            # 检查方向一致性
            all_bullish = all(d >= 0 for d in directions)
            all_bearish = all(d <= 0 for d in directions)
            aligned = all_bullish or all_bearish

            if aligned:
                # 方向一致时权重翻倍
                multiplier = 1.5
                all_signals.append(f"✅ 多周期方向一致，权重x{multiplier}")
            else:
                # 方向矛盾时降低权重
                multiplier = 0.5
                all_signals.append("⚠️ 多周期方向矛盾，权重x0.5")

            # 加权计算
            for tf, weight in weights.items():
                total_score += tf_scores[tf] * weight * multiplier

            # 归一化到 -10 ~ +10
            max_possible = sum(weights.values()) * 10 * 1.5
            total_score = max(-10.0, min(10.0, total_score / max_possible * 10))

            return {
                "score": round(total_score, 2),
                "signals": all_signals,
                "tf_details": {
                    "scores": tf_scores,
                    "signals": tf_signals,
                    "directions": directions,
                    "aligned": aligned,
                },
            }
        except Exception as e:
            log.error(f"多周期评分失败: {e}")
            return {
                "score": 0.0,
                "signals": [f"多周期分析失败: {e}"],
                "tf_details": {},
            }

    def generate_composite_score(
        self,
        tech_score: float,
        sentiment_score: float,
        macro_score: float,
        multi_tf_score: float,
    ) -> dict:
        """综合评分。

        加权: tech*2 + multi_tf*1.5 + sentiment*1 + macro*0.5
        归一化到 -20 到 +20。

        Args:
            tech_score: 技术面评分 (-10 ~ +10)
            sentiment_score: 情绪面评分 (-5 ~ +5)
            macro_score: 宏观面评分 (-5 ~ +5)
            multi_tf_score: 多周期评分 (-10 ~ +10)

        Returns:
            {total_score, decision, confidence, components}
        """
        try:
            # 加权计算
            raw = (
                tech_score * 2.0
                + multi_tf_score * 1.5
                + sentiment_score * 1.0
                + macro_score * 0.5
            )

            # 归一化: 最大可能值 = 10*2 + 10*1.5 + 5*1 + 5*0.5 = 20 + 15 + 5 + 2.5 = 42.5
            max_possible = 42.5
            normalized = raw / max_possible * 20.0
            normalized = max(-20.0, min(20.0, normalized))
            total_score = round(normalized, 1)

            # 决策
            if total_score >= self.signal_threshold:
                decision = "LONG"
            elif total_score <= -self.signal_threshold:
                decision = "SHORT"
            else:
                decision = "HOLD"

            # 信心度（0~100%）
            confidence = round(abs(total_score) / 20.0 * 100, 1)

            return {
                "total_score": total_score,
                "decision": decision,
                "confidence": confidence,
                "components": {
                    "tech_score": tech_score,
                    "multi_tf_score": multi_tf_score,
                    "sentiment_score": sentiment_score,
                    "macro_score": macro_score,
                    "weights": {
                        "tech": 2.0,
                        "multi_tf": 1.5,
                        "sentiment": 1.0,
                        "macro": 0.5,
                    },
                    "raw": round(raw, 2),
                },
            }
        except Exception as e:
            log.error(f"综合评分失败: {e}")
            return {
                "total_score": 0.0,
                "decision": "HOLD",
                "confidence": 0.0,
                "components": {
                    "tech_score": tech_score,
                    "multi_tf_score": multi_tf_score,
                    "sentiment_score": sentiment_score,
                    "macro_score": macro_score,
                    "weights": {},
                    "raw": 0.0,
                },
            }

    def check_entry_conditions(
        self, composite: dict, position: Optional[dict]
    ) -> dict:
        """检查入场条件。

        - 信号强度是否达标 (>=8 开多, <=-8 开空)
        - 是否已有持仓
        - 方向是否一致

        Args:
            composite: 综合评分结果（由 generate_composite_score 返回）。
            position: 当前持仓信息，无持仓时为 None。

        Returns:
            {should_enter: bool, side: str|None, reason: str}
        """
        try:
            total_score = composite.get("total_score", 0)
            decision = composite.get("decision", "HOLD")

            if decision == "HOLD":
                return {
                    "should_enter": False,
                    "side": None,
                    "reason": f"信号强度不足: {total_score:+.1f} (阈值: ±{self.signal_threshold})",
                }

            side = "long" if decision == "LONG" else "short"

            # 已有同方向持仓，不加仓
            if position is not None:
                if position.get("side") == side:
                    return {
                        "should_enter": False,
                        "side": None,
                        "reason": f"已有{side}仓位，不加仓",
                    }
                # 反向信号会在 check_exit_conditions 处理

            return {
                "should_enter": True,
                "side": side,
                "reason": f"{'做多' if side == 'long' else '做空'}信号: {total_score:+.1f}",
            }
        except Exception as e:
            log.error(f"检查入场条件失败: {e}")
            return {
                "should_enter": False,
                "side": None,
                "reason": f"入场检查异常: {e}",
            }

    def check_exit_conditions(
        self, composite: dict, position: dict
    ) -> dict:
        """检查出场条件。

        优先级:
        - P0: 信号反转 — total_score 反向 > reversal_threshold
        - P1: 情绪急转 — sentiment + news 联合评分反向 > 7

        Args:
            composite: 综合评分结果。
            position: 当前持仓信息。

        Returns:
            {should_exit: bool, reason: str, priority: int}
        """
        try:
            if position is None:
                return {"should_exit": False, "reason": "无持仓", "priority": -1}

            total_score = composite.get("total_score", 0)
            pos_side = position.get("side", "")
            components = composite.get("components", {})
            sentiment_score = components.get("sentiment_score", 0)
            multi_tf_score = components.get("multi_tf_score", 0)

            # P0: 信号反转
            reversal_threshold = self.signal_reversal_threshold
            if pos_side == "long" and total_score < -reversal_threshold:
                return {
                    "should_exit": True,
                    "reason": f"P0 信号反转: 多头评分降至 {total_score:+.1f} < -{reversal_threshold}",
                    "priority": 0,
                }
            elif pos_side == "short" and total_score > reversal_threshold:
                return {
                    "should_exit": True,
                    "reason": f"P0 信号反转: 空头评分升至 {total_score:+.1f} > {reversal_threshold}",
                    "priority": 0,
                }

            # P1: 情绪急转（sentiment + multi_tf 联合）
            quick_score = sentiment_score + multi_tf_score
            if pos_side == "long" and quick_score <= -7:
                return {
                    "should_exit": True,
                    "reason": f"P1 情绪急转: 情绪+多周期联合评分 {quick_score:+.1f} <= -7，紧急平多",
                    "priority": 1,
                }
            elif pos_side == "short" and quick_score >= 7:
                return {
                    "should_exit": True,
                    "reason": f"P1 情绪急转: 情绪+多周期联合评分 {quick_score:+.1f} >= 7，紧急平空",
                    "priority": 1,
                }

            return {"should_exit": False, "reason": "无出场信号", "priority": -1}
        except Exception as e:
            log.error(f"检查出场条件失败: {e}")
            return {
                "should_exit": False,
                "reason": f"出场检查异常: {e}",
                "priority": -1,
            }
