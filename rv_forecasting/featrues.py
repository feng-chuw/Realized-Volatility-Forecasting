import pandas as pd
import numpy as np

class Features:
    @staticmethod
    def price_norm(data:pd.DataFrame, column:str, windows) -> np.array:
        # Normalize prices relative to the rolling mean
        assert np.isin([column], data.columns).all()
        _min_periods = (windows-1)*24
        return data[column]/data[column].rolling(windows*24, min_periods=_min_periods).mean()

    @staticmethod
    def log_return(data:pd.DataFrame) -> np.array:
        # Compute log returns
        assert np.isin(['close'], data.columns).all()
        _lr = np.log(data['close']).diff()
        return _lr.values

    @staticmethod
    def rv(data:pd.DataFrame, window:float, scale_window:float, shift:int=0) -> np.array:
        # Compute realized volatility
        assert np.isin(['close'], data.columns).all()
        _min_periods = int(0.8 * window) # Minimum observations per rolling window
        _rv = np.sqrt(np.square(np.log(data['close']).diff()).rolling(window = int(window), min_periods = _min_periods).mean() * int(scale_window)) # Annualize hourly returns using 365 * 24 periods
        _rv =  _rv.shift(shift) # Shift by the forecast horizon
        return _rv.values

    @staticmethod
    def rv_24(data:pd.DataFrame, window:float, scale_window:float) -> np.array:
        assert np.isin(['close'], data.columns).all()
        _rv_24 = Features.rv(data, window, scale_window, shift=-24)
        return _rv_24

    @staticmethod
    def BookSkew(data: pd.DataFrame) -> np.array:
        """Measure the bid share of total quoted depth using close_bidsize and close_asksize.

        Args:
            data (pd.DataFrame): Market observations with close_asksize, close_bidsize.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            skew_values = Features.BookSkew(data)
        """
        assert np.isin(['close_asksize', 'close_bidsize'], data.columns).all()
        
        # Compute the bid share of quoted depth
        _skew = data.close_bidsize / (data.close_asksize + data.close_bidsize)
        
        return _skew.values



    @staticmethod
    def DayofWeek(data: pd.DataFrame):
        """Return the weekday of each timestamp, from Monday (0) through Sunday (6).

        Args:
            data (pd.DataFrame): Timestamped market observations.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            dow = Features.DayofWeek(data)
        """
        index_ = pd.to_datetime(data.index.get_level_values(0))
        _dow = index_.weekday
        return _dow.values


    @staticmethod
    def TimeFromMidnight(data: pd.DataFrame):
        """Return time since midnight as a fraction of a day.

        Args:
            data (pd.DataFrame): Timestamped market observations.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            time_since_midnight = Features.TimeFromMidnight(data)
        """
        index_ = pd.to_datetime(data.index.get_level_values(0))
        
        # Compute time since midnight
        _time_since = (index_ - index_.normalize()).seconds / 86400
        
        return _time_since.values

    
    @staticmethod
    def HighOrLow(data: pd.DataFrame, period: int, is_max: bool = False):
        """Measure the rolling high or low of the bid-ask midpoint relative to its current value. Set is_max to select the high.

        Args:
            data (pd.DataFrame): Market observations with close_ask, close_bid.
            period: Rolling window length.
            is_max: Select the rolling high.

        Returns:
            One feature value per input row.
        """
        assert np.isin(['close_ask', 'close_bid'], data.columns).all()
        
        # Compute the midpoint
        _mp = (data.close_ask + data.close_bid) / 2
        
        # Select the rolling maximum or minimum using is_max
        if is_max:
            _val = _mp.rolling(period).max()
        else:
            _val = _mp.rolling(period).min() 
        
        # Measure the relative deviation from the current midpoint
        result = ((_val - _mp) / _mp).values
        
        return result


    @staticmethod
    def TT(data: pd.DataFrame, period: int):
        """Sum total bid and ask depth over the rolling window.

        Args:
            data (pd.DataFrame): Market observations with close_asksize, close_bidsize.
            period: Rolling window length.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            total_order_size = Features.TT(data, period=10)
        """
        
        # Check for required columns data, close_asksize, close_bidsize
        assert np.isin(['close_asksize', 'close_bidsize'], data.columns).all()
        
        # Sum bid and ask depth
        _size = data.close_bidsize + data.close_asksize
        
        # Sum total depth over the window
        result = _size.rolling(period).sum().values
    
        return result


    @staticmethod
    def TTNet(data: pd.DataFrame, period: int):
        """Sum bid depth minus ask depth over the rolling window.

        Args:
            data (pd.DataFrame): Market observations with close_asksize, close_bidsize.
            period: Rolling window length.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            net_order_size = Features.TTNet(data, period=10)
        """
        
        # Check for required columns data, close_asksize, close_bidsize
        assert np.isin(['close_asksize', 'close_bidsize'], data.columns).all()
        
        # Subtract ask depth from bid depth
        _res = data.close_bidsize - data.close_asksize
        
        # Sum net depth over the window
        result = _res.rolling(period).sum().values
        
        return result


    @staticmethod
    def TTNetNum(data: pd.DataFrame, period: int):
        """Sum the signs of bid depth minus ask depth over the rolling window.

        Args:
            data (pd.DataFrame): Market observations with close_asksize, close_bidsize.
            period: Rolling window length.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            net_order_size = Features.TTNetNum(data, period=10)
        """
    
        # Check for required columns data, close_asksize, close_bidsize
        assert np.isin(['close_asksize', 'close_bidsize'], data.columns).all()
        
        # Compute the sign of net depth
        _res = (data.close_bidsize - data.close_asksize).apply(lambda x: np.sign(x))
        
        # Sum signed observations over the window
        result = _res.rolling(period).sum().values
        
        return result


    @staticmethod
    def TTNetNumPct(data: pd.DataFrame, period: int):
        """Sum directional scores over the window. A bid-heavy book scores 1, a tie 0.5 and an ask-heavy book 0.

        Args:
            data (pd.DataFrame): Market observations with close_asksize, close_bidsize.
            period: Rolling window length.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            net_order_size = Features.TTNetNumPct(data, period=10)
        """
        
        # Check for required columns data, close_asksize, close_bidsize
        assert np.isin(['close_asksize', 'close_bidsize'], data.columns).all()
        
        # Map depth imbalance to a directional score
        _res = (data.close_bidsize - data.close_asksize).apply(lambda x: 0.5 * np.sign(x) + 0.5)
        
        # Sum scores using 0 for ask dominance and 1 for bid dominance
        result = _res.rolling(period).sum().values
        
        return result


    @staticmethod
    def TTNum(data: pd.DataFrame, period: int):
        """Count observations with unequal bid and ask sizes over the rolling window.

        Args:
            data (pd.DataFrame): Market observations with close_asksize, close_bidsize.
            period: Rolling window length.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            net_order_size = Features.TTNum(data, period=10)
        """
    
        # Check for required columns data, close_asksize, close_bidsize
        assert np.isin(['close_asksize', 'close_bidsize'], data.columns).all()
        
        # Identify unequal bid and ask depth
        _res = (data.close_bidsize - data.close_asksize).apply(lambda x: np.abs(np.sign(x)))
        
        # Count nonzero imbalances over the window
        result = _res.rolling(period).sum().values
        
        return result


    @staticmethod
    def TTToLevelRatio(data: pd.DataFrame):
        """Measure the fraction of cumulative absolute depth imbalance attributable to excess ask depth.

        Args:
            data (pd.DataFrame): Market observations with close_asksize, close_bidsize.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            order_ratio = Features.TTToLevelRatio(data)
        """
        
        # Check for required columns data, close_asksize, close_bidsize
        assert np.isin(['close_asksize', 'close_bidsize'], data.columns).all()
        
        # Accumulate the negative differences separately for each side
        _bids = np.cumsum(np.signbit(data.close_bidsize - data.close_asksize) * (data.close_bidsize - data.close_asksize))
        _asks = np.cumsum(np.signbit(data.close_asksize - data.close_bidsize) * (data.close_asksize - data.close_bidsize))
        
        # Compute the share of cumulative absolute imbalance
        result = (_bids / (_asks + _bids)).values
        
        return result


    @staticmethod
    def VolumeChangeRatio(data: pd.DataFrame):
        """Track changes in quoted size on the dominant side of the order book.

        Args:
            data (pd.DataFrame): Market observations with close_asksize, close_bidsize.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            volume_ratio = Features.VolumeChangeRatio(data)
        """
    
        # Check for required columns data, close_asksize, close_bidsize
        assert np.isin(['close_asksize', 'close_bidsize'], data.columns).all()
        
        # Identify the side with greater depth, assigning ties to the ask
        is_bid = data.close_bidsize > data.close_asksize
        is_ask = data.close_bidsize <= data.close_asksize
        
        # Track changes in quoted size using a tolerance of 1e-5
        _bidsize = ((data.close_bidsize.diff() > 1e-5) * data.close_bidsize +
                    (data.close_bidsize.diff() < -1e-5) * data.close_bidsize.shift(1) +
                    (data.close_bidsize.diff().abs() <= 1e-5) * data.close_bidsize.diff().abs())

        _asksize = ((data.close_asksize.diff() > 1e-5) * data.close_asksize +
                    (data.close_asksize.diff() < -1e-5) * data.close_asksize.shift(1) +
                    (data.close_asksize.diff().abs() <= 1e-5) * data.close_asksize.diff().abs())
        
        # Select the size measure for the dominant side
        result = (is_bid * _bidsize + is_ask * _asksize).values
        
        return result

    
    @staticmethod
    def vwap_balance(data: pd.DataFrame, is_abs=True):
        """Compute the buy-side minus sell-side VWAP. Return the absolute difference if is_abs is true, otherwise keep the sign.

        Args:
            data (pd.DataFrame): Market observations with vwap_buy, vwap_sell.
            is_abs: Return absolute values.

        Returns:
            One feature value per input row.
        """
        
        # Check for required columns data, vwap_buy, vwap_sell
        assert np.isin(['vwap_buy', 'vwap_sell'], data.columns).all()
        
        # Compute the buy-side minus sell-side VWAP
        _res = data['vwap_buy'] - data['vwap_sell']
        
        # Return the absolute difference if is_abs is true, otherwise keep the sign
        result = abs(_res) if is_abs else _res
        
        return result

    
    @staticmethod
    def volume_imbalance(data: pd.DataFrame, is_abs=True):
        """Compute the buy-side minus sell-side volume. Return the absolute difference if is_abs is true, otherwise keep the sign.

        Args:
            data (pd.DataFrame): Market observations with volume_buy, volume_sell.
            is_abs: Return absolute values.

        Returns:
            One feature value per input row.
        """
    
        # Check for required columns data, volume_buy, volume_sell
        assert np.isin(['volume_buy', 'volume_sell'], data.columns).all()
        
        # Compute the buy-side minus sell-side volume
        _res = data['volume_buy'] - data['volume_sell']
        
        # Return the absolute difference if is_abs is true, otherwise keep the sign
        result = abs(_res) if is_abs else _res
        
        return result


    @staticmethod
    def tradeval_imbalance(data: pd.DataFrame, is_abs=True):
        """Compute the buy-side minus sell-side traded value. Return the absolute difference if is_abs is true, otherwise keep the sign.

        Args:
            data (pd.DataFrame): Market observations with tradeval_buy, tradeval_sell.
            is_abs: Return absolute values.

        Returns:
            One feature value per input row.
        """
    
        # Check for required columns data, tradeval_buy, tradeval_sell
        assert np.isin(['tradeval_buy', 'tradeval_sell'], data.columns).all()
        
        # Compute the buy-side minus sell-side traded value
        _res = data['tradeval_buy'] - data['tradeval_sell']
        
        # Return the absolute difference if is_abs is true, otherwise keep the sign
        result = abs(_res) if is_abs else _res
        
        return result


    @staticmethod
    def ntrade_imbalance(data: pd.DataFrame, is_abs=True):
        """Compute the buy-side minus sell-side trade count. Return the absolute difference if is_abs is true, otherwise keep the sign.

        Args:
            data (pd.DataFrame): Market observations with ntrade_buy, ntrade_sell.
            is_abs: Return absolute values.

        Returns:
            One feature value per input row.
        """
    
        # Check for required columns data, ntrade_buy, ntrade_sell
        assert np.isin(['ntrade_buy', 'ntrade_sell'], data.columns).all()
        
        # Compute the buy-side minus sell-side trade count
        _res = data['ntrade_buy'] - data['ntrade_sell']
        
        # Return the absolute difference if is_abs is true, otherwise keep the sign
        result = abs(_res) if is_abs else _res
        
        return result


    @staticmethod
    def ntrade_up_imbalance(data: pd.DataFrame, is_abs=True):
        """Compute the buy-side minus sell-side uptick count. Return the absolute difference if is_abs is true, otherwise keep the sign.

        Args:
            data (pd.DataFrame): Market observations with ntrade_up_buy, ntrade_up_sell.
            is_abs: Return absolute values.

        Returns:
            One feature value per input row.
        """
        
        # Check for required columns data, ntrade_up_buy, ntrade_up_sell
        assert np.isin(['ntrade_up_buy', 'ntrade_up_sell'], data.columns).all()
        
        # Compute the buy-side minus sell-side uptick count
        _res = data['ntrade_up_buy'] - data['ntrade_up_sell']
        
        # Return the absolute difference if is_abs is true, otherwise keep the sign
        result = abs(_res) if is_abs else _res
        
        return result


    @staticmethod
    def ntrade_down_imbalance(data: pd.DataFrame, is_abs=True):
        """Compute the buy-side minus sell-side downtick count. Return the absolute difference if is_abs is true, otherwise keep the sign.

        Args:
            data (pd.DataFrame): Market observations with ntrade_down_buy, ntrade_down_sell.
            is_abs: Return absolute values.

        Returns:
            One feature value per input row.
        """
    
        # Check for required columns data, ntrade_down_buy, ntrade_down_sell
        assert np.isin(['ntrade_down_buy', 'ntrade_down_sell'], data.columns).all()
        
        # Compute the buy-side minus sell-side downtick count
        _res = data['ntrade_down_buy'] - data['ntrade_down_sell']
        
        # Return the absolute difference if is_abs is true, otherwise keep the sign
        result = abs(_res) if is_abs else _res
        
        return result


    @staticmethod
    def ntrade_flat_imbalance(data: pd.DataFrame, is_abs=True):
        """Compute the buy-side minus sell-side unchanged-price trade count. Return the absolute difference if is_abs is true, otherwise keep the sign.

        Args:
            data (pd.DataFrame): Market observations with ntrade_flat_buy, ntrade_flat_sell.
            is_abs: Return absolute values.

        Returns:
            One feature value per input row.
        """
    
        # Check for required columns data, ntrade_flat_buy, ntrade_flat_sell
        assert np.isin(['ntrade_flat_buy', 'ntrade_flat_sell'], data.columns).all()
        
        # Compute the buy-side minus sell-side unchanged-price trade count
        _res = data['ntrade_flat_buy'] - data['ntrade_flat_sell']
        
        # Return the absolute difference if is_abs is true, otherwise keep the sign
        result = abs(_res) if is_abs else _res
        
        return result

    
 
    @staticmethod
    def relative_trade_volume(data: pd.DataFrame, sw: int = 24, lw: int = 720):
        """Compare the average volume over short and long windows. Return the short-to-long ratio.

        Args:
            data (pd.DataFrame): Market observations with volume.
            sw: Short window length.
            lw: Long window length.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            relative_volume = Features.relative_trade_volume(data, sw=24, lw=720)
        """
    
        # Check for required columns data, volume
        assert np.isin(['volume'], data.columns)
        
        # Compute the short- and long-window average volume
        short_term_avg = data['volume'].rolling(window=sw, min_periods=int(0.8 * sw)).mean()
        long_term_avg = data['volume'].rolling(window=lw, min_periods=int(0.8 * lw)).mean()
        
        # Divide the short-window statistic by the long-window statistic
        _res = short_term_avg / long_term_avg
        
        return _res

    
    @staticmethod
    def relative_tradeval(data: pd.DataFrame, sw: int = 24, lw: int = 720):
        """Compare the average traded value over short and long windows. Return the short-to-long ratio.

        Args:
            data (pd.DataFrame): Market observations with tradeval.
            sw: Short window length.
            lw: Long window length.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            relative_tradeval = Features.relative_tradeval(data, sw=24, lw=720)
        """
    
        # Check for required columns data, tradeval
        assert np.isin(['tradeval'], data.columns)
        
        # Compute the short- and long-window average traded value
        short_term_avg = data['tradeval'].rolling(window=sw, min_periods=int(0.8 * sw)).mean()
        long_term_avg = data['tradeval'].rolling(window=lw, min_periods=int(0.8 * lw)).mean()
        
        # Divide the short-window statistic by the long-window statistic
        _res = short_term_avg / long_term_avg
        
        return _res


    @staticmethod
    def relative_ntrade(data: pd.DataFrame, sw: int = 24, lw: int = 720):
        """Compare the average trade count over short and long windows. Return the short-to-long ratio.

        Args:
            data (pd.DataFrame): Market observations with ntrade.
            sw: Short window length.
            lw: Long window length.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            relative_ntrade = Features.relative_ntrade(data, sw=24, lw=720)
        """
    
        # Check for required columns data, ntrade
        assert np.isin(['ntrade'], data.columns)
        
        # Compute the short- and long-window average trade count
        short_term_avg = data['ntrade'].rolling(window=sw, min_periods=int(0.8 * sw)).mean()
        long_term_avg = data['ntrade'].rolling(window=lw, min_periods=int(0.8 * lw)).mean()
        
        # Divide the short-window statistic by the long-window statistic
        _res = short_term_avg / long_term_avg
        
        return _res

    
    @staticmethod
    def relative_high_ratio(data: pd.DataFrame, sw: int = 3, lw: int = 72):
        """Compare the highest price over short and long windows. Return the short-to-long ratio.

        Args:
            data (pd.DataFrame): Market observations with high.
            sw: Short window length.
            lw: Long window length.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            relative_high = Features.relative_high_ratio(data, sw=3, lw=72)
        """
    
        # Check for required columns data, high
        assert np.isin(['high'], data.columns)
        
        # Compute the short- and long-window highest price
        short_term_max = data['high'].rolling(window=sw, min_periods=int(0.8 * sw)).max()
        long_term_max = data['high'].rolling(window=lw, min_periods=int(0.8 * lw)).max()
        
        # Divide the short-window statistic by the long-window statistic
        _res = short_term_max / long_term_max
        
        return _res


    @staticmethod
    def relative_low_ratio(data: pd.DataFrame, sw: int = 3, lw: int = 72):
        """Compare the lowest price over short and long windows. Return the short-to-long ratio.

        Args:
            data (pd.DataFrame): Market observations with low.
            sw: Short window length.
            lw: Long window length.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            relative_low = Features.relative_low_ratio(data, sw=3, lw=72)
        """
    
        # Check for required columns data, low
        assert np.isin(['low'], data.columns)
        
        # Compute the short- and long-window lowest price
        short_term_min = data['low'].rolling(window=sw, min_periods=int(0.8 * sw)).min()
        long_term_min = data['low'].rolling(window=lw, min_periods=int(0.8 * lw)).min()
        
        # Divide the short-window statistic by the long-window statistic
        _res = short_term_min / long_term_min
        
        return _res


    @staticmethod
    def relative_spread(data: pd.DataFrame, sw: int = 72, lw: int = 720):
        """Compare the average bid-ask spread over short and long windows. Return the short-to-long ratio.

        Args:
            data (pd.DataFrame): Market observations with close_ask, close_bid.
            sw: Short window length.
            lw: Long window length.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            relative_spread = Features.relative_spread(data, sw=72, lw=720)
        """
    
        # Check for required columns data, close_ask, close_bid
        assert np.isin(['close_ask', 'close_bid'], data.columns).all()
        
        # Subtract the best bid from the best ask
        data['spread'] = data['close_ask'] - data['close_bid']
        
        # Compute the short- and long-window average bid-ask spread
        short_term_avg = data['spread'].rolling(window=sw, min_periods=int(0.8 * sw)).mean()
        long_term_avg = data['spread'].rolling(window=lw, min_periods=int(0.8 * lw)).mean()
        
        # Divide the short-window statistic by the long-window statistic
        _res = short_term_avg / long_term_avg
        
        return _res

  
    @staticmethod
    def corr_high_low(data: pd.DataFrame, w: int = 120):
        """Compute the rolling correlation between high and low prices.

        Args:
            data (pd.DataFrame): Market observations with high, low.
            w: Rolling window length.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            corr_high_low = Features.corr_high_low(data, w=120)
        """
        
        # Check for required columns data, high, low
        assert np.isin(['high', 'low'], data.columns).all()
        
        # Compute the rolling correlation of highs and lows
        _res = data['high'].rolling(window=w, min_periods=int(0.8 * w)).corr(data['low'])
        
        return _res


    @staticmethod
    def super_high_low(data: pd.DataFrame, w: int = 168):
        """Divide the rolling minimum high by the rolling maximum low.

        Args:
            data (pd.DataFrame): Market observations with high, low.
            w: Rolling window length.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            super_high_low = Features.super_high_low(data, w=168)
        """
        
        # Check for required columns data, high, low
        assert np.isin(['high', 'low'], data.columns).all()
        
        # Find the rolling minimum high and maximum low
        rolling_min_high = data['high'].rolling(window=w, min_periods=int(0.8 * w)).min()
        rolling_max_low = data['low'].rolling(window=w, min_periods=int(0.8 * w)).max()
    
        # Divide the minimum high by the maximum low
        _res = rolling_min_high / rolling_max_low
        
        return _res


    @staticmethod
    def corr_high_rank_volume(data: pd.DataFrame, w: int = 168):
        """Compute the rolling correlation between highs and volume ranks.

        Args:
            data (pd.DataFrame): Market observations with high, volume.
            w: Rolling window length.

        Returns:
            One feature value per input row.

        Example:
            data = pd DataFrame(...)
            corr_high_rank_volume = Features.corr_high_rank_volume(data, w=168)
        """
    
        # Check for required columns data, high, volume
        assert np.isin(['high', 'volume'], data.columns).all()
        
        # Rank volume across observations
        rank_vol = data['volume'].rank()
        
        # Correlate highs with volume ranks over the window
        _res = data['high'].rolling(window=w, min_periods=int(0.8 * w)).corr(rank_vol)
        
        return _res



    @staticmethod
    def price_diff_ratio(data: pd.DataFrame, sw: int = 24, lw: int = 720):
        """Compare the average absolute VWAP change over short and long windows. Return the short-to-long ratio.

        Args:
            data (pd.DataFrame): Market observations with vwap.
            sw: Short window length.
            lw: Long window length.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            price_diff_ratio = Features.price_diff_ratio(data, sw=24, lw=720)
        """
    
        # Check for required columns data, vwap
        assert np.isin(['vwap'], data.columns).all()
        
        # Compute absolute changes in VWAP
        vwap_diff = data['vwap'].diff().abs()
        
        # Compute the short- and long-window average absolute VWAP change
        short_term_avg = vwap_diff.rolling(window=sw, min_periods=int(0.8 * sw)).mean()
        long_term_avg = vwap_diff.rolling(window=lw, min_periods=int(0.8 * lw)).mean()
        
        # Divide the short-window statistic by the long-window statistic
        _res = short_term_avg / long_term_avg
        
        return _res



    @staticmethod
    def corr_std_high_vol(data: pd.DataFrame, w: int = 168):
        """Multiply the rolling correlation of highs and volume by the rank of the rolling standard deviation of highs.

        Args:
            data (pd.DataFrame): Market observations with high, volume.
            w: Rolling window length.

        Returns:
            One feature value per input row.

        Example:
            data = pd.DataFrame(...)
            corr_std_high_vol = Features.corr_std_high_vol(data, w=168)
        """
    
        # Check for required columns data, high, volume
        assert np.isin(['high', 'volume'], data.columns).all()
        
        # Compute rolling high-volume correlation
        corr_high_vol = data['high'].rolling(window=w, min_periods=int(0.8 * w)).corr(data['volume'])
        
        # Compute the rolling standard deviation of highs
        std_high = data['high'].rolling(window=w, min_periods=int(0.8 * w)).std()
        
        # Multiply the correlation by the rank of the rolling standard deviation
        _res = corr_high_vol * std_high.rank()
        
        return _res



 