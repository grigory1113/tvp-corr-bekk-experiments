# data_processor.py
import pandas as pd
import numpy as np
from arch import arch_model
from scipy.stats import t, norm
import matplotlib.pyplot as plt

class DataProcessor:
    """Обработка данных для ETF XLE и XLK"""
    
    @staticmethod
    def load_etf_data(xle_path='data/XLE ETF Stock Price History.csv',
                      xlk_path='data/XLK ETF Stock Price History.csv',
                      frequency='D'):
        """
        Загрузка и подготовка данных XLE (энергетика) и XLK (технологии)
        
        Параметры:
        -----------
        xle_path : str
            Путь к файлу с данными XLE
        xlk_path : str
            Путь к файлу с данными XLK
        frequency : str
            Частота агрегации: 'D' (день), 'W' (неделя), 'M' (месяц), 'Q' (квартал)
        """
        # Загрузка данных
        xle_df = pd.read_csv(xle_path)
        xlk_df = pd.read_csv(xlk_path)
        
        # Предполагаем, что в файлах есть колонки 'Date' и 'Close' или 'Price'
        # Адаптируем под реальные названия столбцов
        date_col = 'Date'
        price_col = 'Value'
        
        xle_df[date_col] = pd.to_datetime(xle_df[date_col])
        xlk_df[date_col] = pd.to_datetime(xlk_df[date_col])
        
        # Сортировка по дате
        xle_df = xle_df.sort_values(date_col)
        xlk_df = xlk_df.sort_values(date_col)
        
        # Агрегация по частоте
        if frequency == 'D':
            xle_agg = xle_df.set_index(date_col)[price_col].resample('D').last().dropna().reset_index()
            xlk_agg = xlk_df.set_index(date_col)[price_col].resample('D').last().dropna().reset_index()
        elif frequency == 'W':
            xle_agg = xle_df.set_index(date_col)[price_col].resample('W').last().dropna().reset_index()
            xlk_agg = xlk_df.set_index(date_col)[price_col].resample('W').last().dropna().reset_index()
        elif frequency == 'M':
            xle_agg = xle_df.set_index(date_col)[price_col].resample('M').last().dropna().reset_index()
            xlk_agg = xlk_df.set_index(date_col)[price_col].resample('M').last().dropna().reset_index()
        elif frequency == 'Q':
            xle_agg = xle_df.set_index(date_col)[price_col].resample('Q').last().dropna().reset_index()
            xlk_agg = xlk_df.set_index(date_col)[price_col].resample('Q').last().dropna().reset_index()
        else:
            raise ValueError(f"Неизвестная частота: {frequency}")
        
        # Переименование колонок
        xle_agg.columns = ['date', 'xle_price']
        xlk_agg.columns = ['date', 'xlk_price']
        
        # Объединение по датам
        merged = pd.merge(xle_agg, xlk_agg, on='date', how='inner')
        merged = merged.dropna()
        
        # Расчёт процентных изменений (доходностей)
        merged['xle_growth'] = merged['xle_price'].pct_change() * 100
        merged['xlk_growth'] = merged['xlk_price'].pct_change() * 100
        
        # Удаление NaN
        merged = merged.dropna().reset_index(drop=True)
        
        # Подготовка данных для модели
        n = len(merged)
        z = merged['xlk_growth'].to_numpy().reshape(n, 1)      # зависимая переменная (XLK)
        x_raw = merged['xle_growth'].to_numpy().reshape(n, 1)  # регрессор (XLE)
        x = np.concatenate((np.ones([n, 1]), x_raw), axis=1)   # с константой
        
        dates = merged['date'].values
        
        return {
            'z': z,
            'x': x,
            'x_raw': x_raw,
            'dates': dates,
            'xle_prices': merged['xle_price'].values,
            'xlk_prices': merged['xlk_price'].values,
            'xle_growth': merged['xle_growth'].values,
            'xlk_growth': merged['xlk_growth'].values,
            'n': n
        }
    
    @staticmethod
    def estimate_x_variance(x_raw, method='garch', model_params=None):
        """
        Оценка дисперсии ряда x (XLE)
        
        Параметры:
        -----------
        method : str
            'garch' - модель GARCH
            'rolling' - скользящее окно
            'ewma' - экспоненциально взвешенное скользящее среднее
        model_params : dict
            Параметры модели
        
        Возвращает:
        --------
        x_variance : array
            Оценка дисперсии x
        model_results : dict
            Результаты моделирования
        """
        if method == 'garch':
            if model_params is None:
                model_params = {'p': 1, 'q': 0, 'mean': 'constant', 'dist': 'normal'}
            
            model = arch_model(x_raw.flatten(), 
                              vol='Garch', 
                              p=model_params.get('p', 1), 
                              q=model_params.get('q', 0), 
                              mean='constant', 
                              dist=model_params.get('dist', 'normal'))
            
            res = model.fit(disp='off')
            x_variance = res.conditional_volatility ** 2
            
            return x_variance, {'model': res}
            
        elif method == 'rolling':
            if model_params is None:
                model_params = {'window': 20}
            
            window = model_params.get('window', 20)
            x_variance = pd.Series(x_raw.flatten()).rolling(window=window).var().values
            
            # Заполнение начала
            if len(x_variance) > window:
                x_variance[:window] = x_variance[window]
            else:
                x_variance[:] = np.var(x_raw.flatten())
            
            return x_variance, {}
            
        elif method == 'ewma':
            if model_params is None:
                model_params = {'alpha': 0.06}
            
            alpha = model_params.get('alpha', 0.06)
            squared_returns = x_raw.flatten() ** 2
            n = len(squared_returns)
            ewma_variance = np.zeros(n)
            ewma_variance[0] = np.var(x_raw[:min(10, n)])
            
            for i in range(1, n):
                ewma_variance[i] = (1 - alpha) * ewma_variance[i-1] + alpha * squared_returns[i]
            
            return ewma_variance, {}
        else:
            raise ValueError(f"Неизвестный метод: {method}")
    
    @staticmethod
    def calculate_rolling_correlation(z, x_raw, window=30):
        """
        Расчёт скользящей корреляции между z и x_raw
        
        Параметры:
        -----------
        window : int
            Размер окна
        """
        n = len(z)
        correlations = []
        
        for i in range(n - window + 1):
            corr = np.corrcoef(z[i:i+window].flatten(), 
                              x_raw[i:i+window].flatten())[0, 1]
            correlations.append(corr)
        
        # Дублируем первое и последнее значение для выравнивания длины
        padding_before = window // 2
        padding_after = n - len(correlations) - padding_before
        
        if padding_before > 0:
            correlations = [correlations[0]] * padding_before + correlations
        if padding_after > 0:
            correlations = correlations + [correlations[-1]] * padding_after
        
        # Обрезаем до n, если получилось больше
        correlations = np.array(correlations[:n])
        
        return correlations
    
    @staticmethod
    def plot_raw_data(data):
        """
        Визуализация исходных данных (цены и доходности)
        """
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        
        # Цены
        axes[0].plot(data['dates'], data['xle_prices'], label='XLE (Энергетика)', color='blue', alpha=0.7)
        axes[0].plot(data['dates'], data['xlk_prices'], label='XLK (Технологии)', color='red', alpha=0.7)
        axes[0].set_ylabel('Цена')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].set_title('Динамика цен ETF')
        
        # Процентные изменения
        axes[1].plot(data['dates'], data['xle_growth'], label='XLE, %', color='blue', alpha=0.7)
        axes[1].plot(data['dates'], data['xlk_growth'], label='XLK, %', color='red', alpha=0.7)
        axes[1].set_ylabel('Изменение, %')
        axes[1].set_xlabel('Дата')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_title('Процентные изменения (доходности)')
        
        plt.tight_layout()
        return fig
