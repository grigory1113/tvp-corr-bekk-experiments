import numpy as np
import pandas as pd

def rolling_correlation(x, y, window=100):
    """
    Вычисление скользящей корреляции Пирсона между двумя одномерными массивами.
    Возвращает массив длины len(x), первые (window-1) элементов которого равны NaN.
    """
    df = pd.DataFrame({'x': x, 'y': y})
    roll_corr = df['x'].rolling(window).corr(df['y'])
    return roll_corr.values
