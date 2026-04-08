# config.py
from dataclasses import dataclass, field
import numpy as np


class DataConfig:
    """Конфигурация для генерации синтетических данных."""
    n: int = 1000                     # количество наблюдений
    phi_true: float = 1.0            # истинное значение phi
    gamma_true: float = 1.0          # истинное значение gamma
    sigma2_eta_true: float = 0.3   # истинная дисперсия eta
    Sigma_true: np.ndarray = np.array([[0.01, 0.0], [0.0, 0.01]])  # ковариационная матрица шума коэффициентов
    sigma_p_true: np.ndarray = np.array([[0.015, 0.0], [0.0, 0.015]])  # стандартное отклонение для начальных значений
    color_z: str = '#386cb0'         # цвет для z на графике
    color_a0: str = '#f0027f'        # цвет для a0
    color_a1: str = '#bf5b17'        # цвет для a1


class ModelConfig:
    """Параметры конфигурации для TVP-модели (используются только в экспериментах)."""
    num_iters: int = 2000            # количество итераций MCMC
    burn_in: int = 1800              # разогревочный период
    mu0: float = 10000.0             # гиперпараметр для априорного распределения
    sigma_init: np.ndarray = np.array([[0.015, 0.0], [0.0, 0.015]])  # начальное значение Sigma
    sigma2_eta_init: float = 0.05    # начальное значение sigma2_eta
    gamma_init: float = 1.0          # начальное значение gamma
    phi_init: float = 1.0            # начальное значение phi
    sample_phi: bool = False         # семплировать ли phi
    sample_gamma: bool = False       # семплировать ли gamma
    alpha_phi0: float = 0.5          # параметр априорного бета-распределения для phi
    beta_phi0: float = 0.5           # параметр априорного бета-распределения для phi
    nu0_sigma2_eta: float = 2.0      # параметр априорного гамма-распределения для sigma2_eta
    V0_sigma2_eta: float = 1.0       # масштаб априорного гамма-распределения для sigma2_eta
    gamma_0: float = 2.1             # начальное значение для гамма (если семплируется)
    V0_gamma: float = 0.5            # дисперсия априорного нормального распределения для gamma
    seed: int | None = 25            # зерно генератора случайных чисел


class ExperimentConfig:
    """Общая конфигурация эксперимента."""
    data: DataConfig = DataConfig()
    model: ModelConfig = ModelConfig()
    seed: int = 25
    rolling_window: int = 100         # размер окна для скользящей корреляции
