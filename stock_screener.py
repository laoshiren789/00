import pandas as pd
import akshare as ak
import pandas_ta as ta
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from datetime import datetime

# --- 配置区域 ---
# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 策略中使用的可配置参数
class Config:
    # 策略1: 回踩
    PULLBACK_RANGE = 0.015  # 回踩EMA45的范围 (+-1.5%)
    # 策略2: 突破
    BREAKOUT_MIN = 0.01  # 突破EMA12的最小幅度 (1%)
    # 策略3: 趋势
    TREND_SLOPE_MIN = 0.01  # 趋势斜率最小值 (1%)
    # 策略5: 粘合
    ADHESION_RANGE = 0.01  # 均线粘合度阈值 (1%)
    # 策略7: 黄金交叉
    GOLDEN_CROSS_CONFIRM = 3  # 金叉确认期（天）

# --- 核心选股器类 ---
class AShareStockScreener:
    """
    A股策略选股器
    - 集成多种交易策略
    - 并发执行扫描
    - 自动计算所需技术指标
    """
    def __init__(self, history_period: int = 200):
        """
        初始化选股器
        :param history_period: 获取历史数据的天数，确保足够计算最长周期的指标（如EMA120）
        """
        self.history_period = history_period
        # 将所有策略方法收集到一个列表中
        self.strategies = [
            self.strategy_pullback,
            self.strategy_breakout,
            self.strategy_trend_follow,
            self.strategy_reversal,
            self.strategy_adhesion,
            self.strategy_bear_reversal,
            self.strategy_golden_cross,
            self.strategy_bull_trend
        ]

    def _calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        统一为给定的DataFrame计算所有策略所需的技术指标。
        """
        if df.empty or len(df) < self.history_period / 2: # 确保有足够数据
            return pd.DataFrame()

        # 使用 pandas_ta 库批量计算
        df.ta.ema(length=5, append=True)
        df.ta.ema(length=10, append=True)
        df.ta.ema(length=12, append=True)
        df.ta.ema(length=20, append=True)
        df.ta.ema(length=26, append=True)
        df.ta.ema(length=30, append=True)
        df.ta.ema(length=45, append=True)
        df.ta.ema(length=60, append=True)
        df.ta.ema(length=120, append=True)

        df.ta.macd(append=True) # 计算 'MACD_12_26_9', 'MACDh_12_26_9', 'MACDs_12_26_9'
        df.ta.rsi(append=True)
        df.ta.kdj(append=True)
        df.ta.atr(append=True)
        
        # 重命名 pandas-ta 生成的列，以匹配策略代码中的列名
        df.rename(columns={
            'EMA_5': 'ema5', 'EMA_10': 'ema10', 'EMA_12': 'ema12', 'EMA_20': 'ema20',
            'EMA_26': 'ema26', 'EMA_30': 'ema30', 'EMA_45': 'ema45', 'EMA_60': 'ema60',
            'EMA_120': 'ema120', 'MACD_12_26_9': 'macd', 'MACDh_12_26_9': 'hist',
            'MACDs_12_26_9': 'signal', 'RSI_14': 'rsi', 'K_14_3_3': 'k', 'D_14_3_3': 'd',
            'ATRr_14': 'atr'
        }, inplace=True)
        
        # 计算策略中需要的自定义指标
        df['vol_ma5'] = df['volume'].rolling(window=5).mean()
        df['vol_ma20'] = df['volume'].rolling(window=20).mean()
        df['vol_ma60'] = df['volume'].rolling(window=60).mean()
        df['change_pct'] = df['close'].pct_change() * 100

        # adhesion (粘合度): (max(ema_list) - min(ema_list)) / min(ema_list)
        # 此处简化为20, 30, 60日线的粘合度
        df['adhesion'] = (df[['ema20', 'ema30', 'ema60']].max(axis=1) - df[['ema20', 'ema30', 'ema60']].min(axis=1)) / df[['ema20', 'ema30', 'ema60']].min(axis=1)
        
        # trend_strength: (ema12 - ema60) / ema60
        df['trend_strength'] = (df['ema12'] - df['ema60']) / df['ema60']

        # ema20_slope
        df['ema20_slope'] = df['ema20'].pct_change(periods=1)
        
        # 清理包含NaN的行
        df.dropna(inplace=True)
        df.reset_index(drop=True, inplace=True)
        
        return df

    def _fetch_stock_data(self, stock_code: str) -> pd.DataFrame:
        """
        获取单只股票的日K线历史数据。
        """
        try:
            # akshare需要将A股代码格式化，sh/sz开头
            market_symbol = "sh" if stock_code.startswith('6') else "sz"
            if stock_code.startswith('8') or stock_code.startswith('4'): market_symbol = "bj"

            df = ak.stock_zh_a_hist(symbol=stock_code, period="daily", start_date="20230101", adjust="qfq")
            if df.empty:
                return pd.DataFrame()
            
            # 列名统一为小写，方便后续处理
            df.columns = [
                'date', 'open', 'close', 'high', 'low', 'volume', 
                'turnover', 'amplitude', 'change_pct', 'change_amount', 'turnover_rate'
            ]
            df['date'] = pd.to_datetime(df['date'])
            # 确保数据类型正确
            for col in ['open', 'close', 'high', 'low', 'volume', 'turnover']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            return df
        except Exception as e:
            # logger.warning(f"获取股票 {stock_code} 数据失败: {e}")
            return pd.DataFrame()

    def _analyze_stock(self, stock_info: dict) -> list:
        """
        分析单只股票是否符合任何一个策略。
        :param stock_info: 包含 '代码' 和 '名称' 的字典
        """
        stock_code = stock_info['代码']
        stock_name = stock_info['名称']
        
        df_raw = self._fetch_stock_data(stock_code)
        if df_raw.empty or len(df_raw) < 60: # 至少需要60天数据
            return []
            
        df_processed = self._calculate_indicators(df_raw.copy())
        if df_processed.empty:
            return []

        triggered_signals = []
        for strategy_func in self.strategies:
            try:
                score, signals = strategy_func(df_processed)
                if score > 0:
                    triggered_signals.append({
                        "代码": stock_code,
                        "名称": stock_name,
                        "策略名称": strategy_func.__doc__.split('：')[1].split('-')[0].strip(),
                        "得分": score,
                        "触发信号": ", ".join(signals),
                        "最新收盘价": df_processed.iloc[-1]['close']
                    })
            except Exception as e:
                # logger.error(f"股票 {stock_code} 执行策略 {strategy_func.__name__} 失败: {e}")
                continue # 单个策略失败不影响其他策略
        
        return triggered_signals

    def run(self, stock_list: pd.DataFrame, min_score: int = 40, max_workers: int = 16):
        """
        在给定的股票列表上并发执行所有策略。
        :param stock_list: 包含 '代码' 和 '名称' 列的DataFrame
        :param min_score: 筛选结果的最低分
        :param max_workers: 并发执行的线程数
        :return: 包含所有符合条件结果的DataFrame
        """
        all_results = []
        stock_info_list = stock_list.to_dict('records')

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 创建任务列表
            futures = [executor.submit(self._analyze_stock, stock) for stock in stock_info_list]
            
            # 使用tqdm显示进度条
            for future in tqdm(as_completed(futures), total=len(stock_info_list), desc="扫描股票中"):
                try:
                    result = future.result()
                    if result:
                        all_results.extend(result)
                except Exception as e:
                    logger.error(f"处理任务时发生错误: {e}")

        if not all_results:
            return pd.DataFrame()

        results_df = pd.DataFrame(all_results)
        # 筛选、排序和整理
        final_df = results_df[results_df['得分'] >= min_score].copy()
        final_df.sort_values(by='得分', ascending=False, inplace=True)
        final_df.reset_index(drop=True, inplace=True)
        
        return final_df

    # --- 八大策略定义 ---
    # (这里直接复制粘贴您提供的八个策略函数)
    def strategy_pullback(self, df):
        """策略1：经典回踩 - 稳健买点"""
        try:
            if len(df) < 10: return 0, ["数据不足"]
            latest = df.iloc[-1]
            score, signals = 0, []
            if not (latest['ema12'] > latest['ema26'] > latest['ema45'] > latest['ema60']): return 0, ["非多头排列"]
            score += 30; signals.append("多头排列")
            dist_45 = (latest['close'] - latest['ema45']) / latest['ema45']
            if abs(dist_45) <= Config.PULLBACK_RANGE:
                score += 40; signals.append(f"回踩EMA45({dist_45:+.1%})")
            elif abs(dist_45) <= 0.03: score += 25
            else: return score, signals
            if latest['macd'] > latest['signal'] and latest['macd'] > 0:
                score += 15; signals.append("MACD金叉")
            vol_ratio = latest['volume'] / latest['vol_ma20'] if latest['vol_ma20'] > 0 else 0
            if 1.1 <= vol_ratio <= 2.0:
                score += 10; signals.append(f"量能{vol_ratio:.1f}倍")
            if latest['close'] > latest['open']: score += 5
            if latest['trend_strength'] > 0.02:
                score += 5; signals.append("趋势强")
            return score, signals
        except Exception as e: return 0, [f"策略执行错误: {e}"]

    def strategy_breakout(self, df):
        """策略2：突破买入 - 爆发力强"""
        try:
            if len(df) < 10: return 0, ["数据不足"]
            latest, prev = df.iloc[-1], df.iloc[-2]
            score, signals = 0, []
            if prev['close'] <= prev['ema12'] and latest['close'] > latest['ema12']:
                breakthrough_pct = (latest['close'] - latest['ema12']) / latest['ema12']
                if breakthrough_pct >= Config.BREAKOUT_MIN:
                    score += 40; signals.append(f"突破EMA12(+{breakthrough_pct:.1%})")
                else: score += 20
            else: return 0, ["未突破"]
            vol_ratio = latest['volume'] / latest['vol_ma20'] if latest['vol_ma20'] > 0 else 0
            if vol_ratio >= 1.8:
                score += 25; signals.append(f"放量{vol_ratio:.1f}倍")
            elif vol_ratio >= 1.3: score += 15
            else: return score, signals
            if len(df) >= 5:
                slope = (latest['ema12'] - df.iloc[-5]['ema12']) / df.iloc[-5]['ema12']
                if slope > 0.02:
                    score += 20; signals.append(f"均线加速({slope:+.1%})")
            if latest['hist'] > prev['hist'] > 0:
                score += 10; signals.append("MACD柱放大")
            if latest['change_pct'] > 8:
                score -= 20; signals.append("涨幅过大")
            return score, signals
        except Exception as e: return 0, [f"策略执行错误: {e}"]

    def strategy_trend_follow(self, df):
        """策略3：趋势跟踪 - 强势持续"""
        try:
            if len(df) < 10: return 0, ["数据不足"]
            latest = df.iloc[-1]
            score, signals = 0, []
            if not (latest['ema12'] > latest['ema26'] > latest['ema45'] > latest['ema60'] > latest['ema120']):
                return 0, ["非完美多头"]
            score += 35; signals.append("完美多头排列")
            if len(df) >= 10:
                slope_5 = (latest['ema45'] - df.iloc[-5]['ema45']) / df.iloc[-5]['ema45']
                slope_10 = (latest['ema45'] - df.iloc[-10]['ema45']) / df.iloc[-10]['ema45']
                if slope_5 > 0.03 and slope_10 > 0.05:
                    score += 30; signals.append(f"趋势加速({slope_5:+.1%})")
                elif slope_5 > Config.TREND_SLOPE_MIN:
                    score += 20; signals.append(f"趋势向上({slope_5:+.1%})")
                else: return score, signals
            dist_12 = (latest['close'] - latest['ema12']) / latest['ema12']
            if 0 < dist_12 <= 0.05:
                score += 20; signals.append("沿EMA12运行")
            elif dist_12 > 0.05: score += 10
            else: return score, signals
            if len(df) >= 10:
                high_10d = df['high'].iloc[-10:].max()
                drawdown = (latest['close'] - high_10d) / high_10d
                if drawdown > -0.05: score += 5
            vol_ratio = latest['volume'] / latest['vol_ma60'] if latest['vol_ma60'] > 0 else 0
            if vol_ratio > 1.2:
                score += 10; signals.append(f"量能活跃({vol_ratio:.1f}倍)")
            return score, signals
        except Exception as e: return 0, [f"策略执行错误: {e}"]

    def strategy_reversal(self, df):
        """策略4：反转抄底 - 超跌反弹"""
        try:
            if len(df) < 20: return 0, ["数据不足"]
            latest, prev = df.iloc[-1], df.iloc[-2]
            score, signals = 0, []
            rsi_min = min(df['rsi'].iloc[-10:])
            if rsi_min < 30:
                score += 25; signals.append(f"RSI超跌({rsi_min:.1f})")
            else: return 0, ["非超跌"]
            if latest['rsi'] > prev['rsi'] and latest['rsi'] < 50:
                score += 20; signals.append(f"RSI回升({latest['rsi']:.1f})")
            else: return score, signals
            low_idx = df['close'].iloc[-20:].idxmin()
            if df.index.get_loc(low_idx) < len(df) - 1:
                price_low, macd_low = df.loc[low_idx, 'close'], df.loc[low_idx, 'macd']
                if latest['close'] > price_low and latest['macd'] > macd_low:
                    score += 30; signals.append("MACD底背离")
            vol_ratio = latest['volume'] / latest['vol_ma5'] if latest['vol_ma5'] > 0 else 0
            if vol_ratio > 1.5:
                score += 15; signals.append(f"放量{vol_ratio:.1f}倍")
            k_range = latest['high'] - latest['low']
            if k_range > 0 and latest['close'] > latest['open'] and (latest['close'] - latest['open']) / k_range > 0.6:
                score += 10; signals.append("大阳线")
            return score, signals
        except Exception as e: return 0, [f"策略执行错误: {e}"]

    def strategy_adhesion(self, df):
        """策略5：粘合突破 - 蓄势待发"""
        try:
            if len(df) < 20: return 0, ["数据不足"]
            latest = df.iloc[-1]
            prev_5 = df.iloc[-6:-1]
            score, signals = 0, []
            adhesion_5d = prev_5['adhesion'].mean()
            if adhesion_5d < Config.ADHESION_RANGE:
                score += 30; signals.append(f"均线粘合({adhesion_5d:.1%})")
            else: return 0, ["非粘合状态"]
            target_ema = max(latest['ema20'], latest['ema30'])
            breakthrough = (latest['close'] - target_ema) / target_ema
            if latest['close'] > target_ema and breakthrough > 0.01:
                score += 40; signals.append(f"粘合突破(+{breakthrough:.1%})")
            else: return score, signals
            vol_ratio = latest['volume'] / prev_5['volume'].mean() if prev_5['volume'].mean() > 0 else 0
            if vol_ratio > 1.5:
                score += 20; signals.append(f"放量{vol_ratio:.1f}倍")
            elif vol_ratio > 1.2: score += 10
            if latest['hist'] > 0 and all(prev_5['hist'] < 0):
                score += 10; signals.append("MACD转正")
            return score, signals
        except Exception as e: return 0, [f"策略执行错误: {e}"]

    def strategy_bear_reversal(self, df):
        """策略6：空头反转 - 拐点捕捉"""
        try:
            if len(df) < 20: return 0, ["数据不足"]
            latest, prev = df.iloc[-1], df.iloc[-2]
            score, signals = 0, []
            prev_10 = df.iloc[-11:-1]
            if not all(prev_10['ema12'] < prev_10['ema26']): return 0, ["非空头排列"]
            if latest['ema12'] > latest['ema26'] and prev['ema12'] <= prev['ema26']:
                score += 40; signals.append("均线金叉")
            else: return 0, ["无金叉信号"]
            if latest['macd'] > latest['signal'] and prev['macd'] <= prev['signal']:
                score += 25; signals.append("MACD金叉")
            vol_ratio = latest['volume'] / latest['vol_ma20'] if latest['vol_ma20'] > 0 else 0
            if vol_ratio > 1.8:
                score += 20; signals.append(f"放量{vol_ratio:.1f}倍")
            elif vol_ratio > 1.3: score += 10
            k_range = latest['high'] - latest['low']
            if k_range > 0 and latest['close'] > latest['open'] and (latest['close'] - latest['open']) / k_range > 0.7:
                score += 15; signals.append("大阳线")
            return score, signals
        except Exception as e: return 0, [f"策略执行错误: {e}"]

    def strategy_golden_cross(self, df):
        """策略7：黄金交叉 - 多周期共振"""
        try:
            if len(df) < 30: return 0, ["数据不足"]
            latest, prev = df.iloc[-1], df.iloc[-2]
            score, signals, cross_count = 0, [], 0
            if latest['ema5'] > latest['ema10'] and prev['ema5'] <= prev['ema10']:
                cross_count += 1; signals.append("5/10金叉")
            days_since_10_20_cross = 0
            for i in range(2, min(10, len(df))):
                p, c = df.iloc[-i], df.iloc[-i+1]
                if p['ema10'] <= p['ema20'] and c['ema10'] > c['ema20']:
                    days_since_10_20_cross = i - 1; break
            if 0 < days_since_10_20_cross <= Config.GOLDEN_CROSS_CONFIRM:
                cross_count += 1; signals.append(f"10/20金叉({days_since_10_20_cross}天前)")
            if latest['macd'] > latest['signal'] and prev['macd'] <= prev['signal']:
                cross_count += 1; signals.append("MACD金叉")
            if latest['k'] > latest['d'] and prev['k'] <= prev['d']:
                cross_count += 1; signals.append("KDJ金叉")
            if cross_count >= 3: score += 50; signals.append("多周期共振")
            elif cross_count == 2: score += 30
            elif cross_count == 1: score += 10
            else: return 0, ["无金叉信号"]
            if latest['ema20_slope'] > 0:
                score += 20; signals.append(f"趋势向上({latest['ema20_slope']:+.1%})")
            vol_ratio = latest['volume'] / latest['vol_ma20'] if latest['vol_ma20'] > 0 else 0
            if vol_ratio > 1.5:
                score += 15; signals.append(f"放量{vol_ratio:.1f}倍")
            elif vol_ratio > 1.2: score += 10
            if 40 <= latest['rsi'] <= 60:
                score += 5; signals.append(f"RSI适中({latest['rsi']:.1f})")
            return score, signals
        except Exception as e: return 0, [f"策略执行错误: {e}"]

    def strategy_bull_trend(self, df):
        """策略8：均线多头 - 长期上涨"""
        try:
            if len(df) < 120: return 0, ["数据不足"]
            latest = df.iloc[-1]
            score, signals = 0, []
            if not (latest['ema5'] > latest['ema10'] > latest['ema20'] > latest['ema30'] > latest['ema60'] > latest['ema120']):
                return 0, ["非完美多头"]
            score += 30; signals.append("完美多头排列")
            long_slope = (latest['ema60'] - df.iloc[-60]['ema60']) / df.iloc[-60]['ema60']
            if long_slope > 0.1:
                score += 30; signals.append(f"强势长牛({long_slope:+.1%})")
            elif long_slope > 0.05:
                score += 20; signals.append(f"稳健上涨({long_slope:+.1%})")
            else: return score, signals
            dist_20 = (latest['close'] - latest['ema20']) / latest['ema20']
            if -0.02 <= dist_20 <= 0.02:
                score += 25; signals.append(f"回踩EMA20({dist_20:+.1%})")
            elif 0.02 < dist_20 <= 0.05:
                score += 15; signals.append(f"接近EMA20({dist_20:+.1%})")
            vol_std_ratio = df['volume'].iloc[-20:].std() / df['volume'].iloc[-20:].mean()
            if vol_std_ratio < 0.5:
                score += 10; signals.append("量能稳定")
            atr_ratio = latest['atr'] / latest['close']
            if atr_ratio < 0.02:
                score += 5; signals.append("低波动")
            return score, signals
        except Exception as e: return 0, [f"策略执行错误: {e}"]


# --- 主程序执行区域 ---
if __name__ == "__main__":
    
    # --- 步骤1: 定义要扫描的股票池 ---
    
    # 示例1: 扫描沪深京A股所有股票 (不含科创板、创业板的ST和*ST)
    logger.info("正在获取全市场股票列表...")
    all_stocks_df = ak.stock_zh_a_spot_em()
    all_stocks_df = all_stocks_df[['代码', '名称']]
    # 过滤掉ST,*ST股, 以及北交所的
    all_stocks_df = all_stocks_df[~all_stocks_df['名称'].str.contains('ST')]
    all_stocks_df = all_stocks_df[all_stocks_df['代码'].str.startswith(('6', '0', '3'))]
    stock_pool = all_stocks_df
    logger.info(f"股票池准备就绪，共 {len(stock_pool)} 只股票。")
    
    # -------------------------------------------------------------
    # # 示例2: 扫描特定行业，例如 "半导体"
    # logger.info("正在获取 '半导体' 行业股票列表...")
    # industry_name = "半导体"
    # industry_stocks_df = ak.stock_board_industry_cons_em(symbol=industry_name)
    # stock_pool = industry_stocks_df[['代码', '名称']]
    # logger.info(f"'{industry_name}' 股票池准备就绪，共 {len(stock_pool)} 只股票。")
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # # 示例3: 扫描特定概念，例如 "人工智能"
    # logger.info("正在获取 '人工智能' 概念股票列表...")
    # concept_name = "人工智能"
    # concept_stocks_df = ak.stock_board_concept_cons_em(symbol=concept_name)
    # stock_pool = concept_stocks_df[['代码', '名称']]
    # logger.info(f"'{concept_name}' 股票池准备就绪，共 {len(stock_pool)} 只股票。")
    # -------------------------------------------------------------

    # --- 步骤2: 初始化并运行选股器 ---
    screener = AShareStockScreener()
    # 运行选股器，设置最低得分门槛
    results = screener.run(stock_pool, min_score=50)

    # --- 步骤3: 显示并保存结果 ---
    if results.empty:
        logger.info("扫描完成，没有找到符合条件的股票。")
    else:
        logger.info(f"扫描完成！共找到 {len(results)} 条符合条件的信号。")
        print("\n" + "="*80)
        print("选股结果:")
        print(results.to_string())
        print("="*80 + "\n")
        
        # 保存到CSV文件
        today_str = datetime.now().strftime('%Y-%m-%d')
        filename = f"stock_screener_results_{today_str}.csv"
        results.to_csv(filename, index=False, encoding='utf_8_sig')
        logger.info(f"结果已保存到文件: {filename}")