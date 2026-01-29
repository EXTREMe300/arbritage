import talib
import numpy as np

def calculate_ema(close_prices, timeperiod):
    """
    Calculates the Exponential Moving Average (EMA) for a given period.
    """
    if len(close_prices) < timeperiod:
        return None
    return talib.EMA(np.array(close_prices), timeperiod=timeperiod)[-1]

def calculate_rsi(close_prices, timeperiod=14):
    """
    Calculates the Relative Strength Index (RSI) for a given period.
    """
    if len(close_prices) < timeperiod:
        return None
    return talib.RSI(np.array(close_prices), timeperiod=timeperiod)[-1]
