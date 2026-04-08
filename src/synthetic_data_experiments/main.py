import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import json

from tvp_correlation.main import Model
from .config import ExperimentConfig
from .data_generator import generate_data, plot_generated_data
from src.utils.bekk_garch import BEKKGARCH
from src.utils.utils import rolling_correlation
from .plot_results import plot_comparison


def calculate_metrics(true: np.ndarray, pred: np.ndarray) -> dict:
    """Расчёт метрик качества: MSE, RMSE, MAE."""
    min_len = min(len(true), len(pred))
    true = true[:min_len]
    pred = pred[:min_len]
    mse = np.mean((pred - true) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(pred - true))
    return {"MSE": mse, "RMSE": rmse, "MAE": mae}


def main():
    exp_config = ExperimentConfig()
    np.random.seed(exp_config.seed)

    # 1. Генерация данных
    print("Генерация синтетических данных...")
    data = generate_data(
        n=exp_config.data.n,
        phi_true=exp_config.data.phi_true,
        gamma_true=exp_config.data.gamma_true,
        sigma2_eta_true=exp_config.data.sigma2_eta_true,
        Sigma_true=exp_config.data.Sigma_true,
        sigma_p_true=exp_config.data.sigma_p_true,
        seed=exp_config.seed
    )

    # Построение графика сгенерированных данных (опционально)
    colors = {'z': exp_config.data.color_z, 'a0': exp_config.data.color_a0, 'a1': exp_config.data.color_a1}
    fig_data = plot_generated_data(data['z'], data['a_true'], colors=colors)
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/generated_data.png', dpi=300, bbox_inches='tight')
    plt.close(fig_data)

    # 2. Запуск TVP-алгоритма
    print("Запуск TVP-алгоритма...")
    tvp_model = Model(
        num_iters=exp_config.model.num_iters,
        burn_in=exp_config.model.burn_in,
        mu0=exp_config.model.mu0,
        sigma_init=exp_config.model.sigma_init,
        sigma2_eta_init=exp_config.model.sigma2_eta_init,
        gamma_init=exp_config.model.gamma_init,
        phi_init=exp_config.model.phi_init,
        sample_phi=exp_config.model.sample_phi,
        sample_gamma=exp_config.model.sample_gamma,
        alpha_phi0=exp_config.model.alpha_phi0,
        beta_phi0=exp_config.model.beta_phi0,
        nu0_sigma2_eta=exp_config.model.nu0_sigma2_eta,
        V0_sigma2_eta=exp_config.model.V0_sigma2_eta,
        gamma_0=exp_config.model.gamma_0,
        V0_gamma=exp_config.model.V0_gamma,
        seed=exp_config.seed
    )
    tvp_results = tvp_model.run(data['z'], data['x'], progress_bar=True)
    tvp_corr, _, _ = tvp_model.compute_correlation(tvp_results)

    # 3. BEKK-GARCH
    print("Оценка BEKK-GARCH...")
    # Используем первые разности для обеспечения стационарности (типично для GARCH)
    x_series = data['x'][:, 1]      # x_raw
    z_series = data['z'].flatten()
    returns_x = np.diff(x_series, prepend=x_series[0])   # простая разность
    returns_z = np.diff(z_series, prepend=z_series[0])
    returns = np.column_stack((returns_x, returns_z))
    # Центрирование доходностей
    returns = returns - returns.mean(axis=0)

    bekk = BEKKGARCH()
    bekk_results = bekk.fit(returns)
    bekk_corr = bekk_results['conditional_correlations']

    # 4. Скользящая корреляция
    print(f"Вычисление скользящей корреляции (окно = {exp_config.rolling_window})...")
    roll_corr = rolling_correlation(x_series, z_series, window=exp_config.rolling_window)

    # 5. Построение сравнительного графика
    print("Создание сравнительного графика...")
    fig = plot_comparison(
        true_corr=data['phro_true'],
        tvp_corr=tvp_corr,
        bekk_corr=bekk_corr,
        rolling_corr=roll_corr,
        save_path="results/comparison.png"
    )
    plt.show()

    # 6. Расчёт метрик (пропускаем NaN в начале скользящей корреляции)
    valid_idx = ~np.isnan(roll_corr)
    metrics = {}
    metrics['TVP'] = calculate_metrics(data['phro_true'], tvp_corr)
    metrics['BEKK-GARCH'] = calculate_metrics(data['phro_true'], bekk_corr)
    metrics['Скользящее окно'] = calculate_metrics(data['phro_true'][valid_idx], roll_corr[valid_idx])

    metrics_df = pd.DataFrame(metrics).T
    print("\nМетрики качества:")
    print(metrics_df.round(6))

    # 7. Сохранение результатов
    metrics_df.to_csv('results/metrics.csv')
    with open('results/bekk_params.json', 'w') as f:
        json.dump({
            'alpha': bekk_results['alpha'],
            'beta': bekk_results['beta'],
            'omega': bekk_results['omega'].tolist()
        }, f, indent=2)

    print("\nРезультаты сохранены в папке 'results'.")


if __name__ == "__main__":
    main()
