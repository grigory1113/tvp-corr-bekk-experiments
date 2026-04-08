# config_etf.py
import numpy as np

class ETFConfig:
    """Конфигурация эксперимента для ETF XLE и XLK"""
    
    # Параметры данных
    DATA_FREQUENCY = 'D'      # 'D' (дневные), 'W', 'M', 'Q'
    ESTIMATE_X_VARIANCE_METHOD = 'garch'  # 'garch', 'rolling', 'ewma'
    
    # Параметры GARCH для оценки дисперсии x
    GARCH_PARAMS = {
        'p': 1,
        'q': 0,
        'mean': 'constant',
        'dist': 'normal'
    }
    
    # Размер окна для скользящей корреляции
    ROLLING_WINDOW = 30
    
    # Параметры MCMC
    MCMC_ITERATIONS = 2000
    BURN_IN_RATIO = 0.9        # 90% на разогрев
    
    # Априорные распределения (настроены для реальных данных)
    class PriorParams:
        # Для Sigma (ковариация переходов a)
        mu0 = 10000
        nu0 = 0.5
        V0 = 0.5
        
        # Для sigma2_eta
        nu0_sigma2_eta = 2
        V0_sigma2_eta = 1
        
        # Для phi (если семплируем)
        alpha_phi0 = 0.5
        beta_phi0 = 0.5
        
        # Для gamma (если семплируем)
        gamma_0 = 2.1
        V0_gamma = 0.5
        
        # Начальные значения
        sigma_init = np.array([[0.015, 0], [0, 0.015]])
        sigma2_eta_init = 0.1
        phi_init = 1.0 
        gamma_init = 1.0
        
        # Флаги семплирования
        sample_phi = False
        sample_gamma = False
    
    # Цвета для графиков
    COLORS = {
        'xle': '#386cb0',       # Синий (XLE)
        'xlk': '#f0027f',       # Малиновый (XLK)
        'correlation_tvp': '#bf5b17',   # Оранжевый
        'correlation_bekk': '#7fc97f',  # Зелёный
        'correlation_rolling': '#beaed4', # Фиолетовый
        'confidence_interval': 'lightblue'
    }
