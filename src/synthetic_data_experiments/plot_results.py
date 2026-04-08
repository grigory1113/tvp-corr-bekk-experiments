# plot_results.py
import matplotlib.pyplot as plt
import numpy as np
from src.synthetic_data_experiments.config import ExperimentConfig

def plot_comparison(
    true_corr: np.ndarray,
    tvp_corr: np.ndarray,
    bekk_corr: np.ndarray,
    rolling_corr: np.ndarray,
    save_path: str = None,
) -> plt.Figure:
    """
    Создание сравнительного графика: TVP, BEKK-GARCH и скользящее окно.
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    window_size = ExperimentConfig.rolling_window

    ax.plot(true_corr, label='Истинная корреляция', color='black', linewidth=3, alpha=0.7)
    ax.plot(tvp_corr, label='Предложенный алгоритм', color='blue', linewidth=2)
    ax.plot(bekk_corr, label='BEKK-GARCH', color='red', linestyle='--', linewidth=1.5)
    ax.plot(rolling_corr, label=f'Скользящее окно (ширина={window_size})', 
            color='green', linestyle='-.', linewidth=1.5, alpha=0.8)

    ax.set_xlabel('Время', fontsize=12)
    ax.set_ylabel('Корреляция', fontsize=12)
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-1.1, 1.1)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig
