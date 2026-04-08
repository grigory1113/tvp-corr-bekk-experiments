# etf_experiment.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import sys
import os

from src.real_data_experiments.config_etf import ETFConfig
from src.real_data_experiments.data_processor import DataProcessor
from tvp_correlation.main import Model
from src.utils.bekk_garch import BEKKGARCH


class ETFExperiment:
    """Эксперимент по оценке корреляции между ETF XLE и XLK"""
    
    def __init__(self, config):
        self.config = config
        self.data = None
        self.x_variance = None
        
    def load_and_prepare_data(self):
        """Загрузка и подготовка данных"""
        print("Загрузка данных...")
        
        self.data = DataProcessor.load_etf_data(
            xle_path='data/XLE ETF Stock Price History.csv',
            xlk_path='data/XLK ETF Stock Price History.csv',
            frequency=self.config.DATA_FREQUENCY
        )
        
        # Оценка дисперсии x (XLE)
        print(f"Оценка дисперсии XLE методом {self.config.ESTIMATE_X_VARIANCE_METHOD}...")
        
        if self.config.ESTIMATE_X_VARIANCE_METHOD == 'garch':
            self.x_variance, garch_results = DataProcessor.estimate_x_variance(
                self.data['x_raw'], 
                method='garch',
                model_params=self.config.GARCH_PARAMS
            )
            print(f"Параметры GARCH модели: {garch_results['model'].params}")
        else:
            self.x_variance, _ = DataProcessor.estimate_x_variance(
                self.data['x_raw'],
                method=self.config.ESTIMATE_X_VARIANCE_METHOD
            )
        
        # Добавляем дисперсию в данные для визуализации
        self.data['x_variance'] = self.x_variance
        
        print(f"Количество наблюдений: {len(self.data['z'])}")
        print(f"Период: {self.data['dates'][0]} - {self.data['dates'][-1]}")
        
        return self.data
    
    def get_model_params(self):
        """Возвращает параметры для конструктора TVPModel."""
        prior = self.config.PriorParams
        return {
            'num_iters': self.config.MCMC_ITERATIONS,
            'burn_in': int(self.config.BURN_IN_RATIO * self.config.MCMC_ITERATIONS),
            'mu0': prior.mu0,
            'sigma_init': prior.sigma_init,
            'sigma2_eta_init': prior.sigma2_eta_init,
            'gamma_init': prior.gamma_init,
            'phi_init': prior.phi_init,
            'sample_phi': prior.sample_phi,
            'sample_gamma': prior.sample_gamma,
            'alpha_phi0': prior.alpha_phi0,
            'beta_phi0': prior.beta_phi0,
            'nu0_sigma2_eta': prior.nu0_sigma2_eta,
            'V0_sigma2_eta': prior.V0_sigma2_eta,
            'gamma_0': prior.gamma_0,
            'V0_gamma': prior.V0_gamma,
            'seed': 42   # фиксированное зерно для воспроизводимости
        }
    
    def run_tvp_algorithm(self):
        """Запуск TVP-алгоритма"""
        print("\nЗапуск TVP-алгоритма...")
        
        params = self.get_model_params()
        tvp_model = Model(**params)
        
        tvp_results = tvp_model.run(
            z=self.data['z'],
            x=self.data['x'],
            progress_bar=True
        )
        
        # Вычисление корреляции с учётом дисперсии x
        correlation, corr_low, corr_up = tvp_model.compute_correlation(
            results=tvp_results,
            burn_in=params['burn_in'],
            x_variance=self.x_variance
        )
        
        # Расчёт стандартизированных остатков
        burn_in = params['burn_in']
        a_post = tvp_results['a_est'][burn_in:, :, :]
        a_mean = np.mean(a_post, axis=0)
        
        sigma_t_post = tvp_results['sigma_t_est_history'][burn_in:, :]
        sigma_t_mean = np.sqrt(np.mean(sigma_t_post, axis=0))
        
        z_flat = self.data['z'].flatten()
        x_raw_flat = self.data['x_raw'].flatten()
        residuals = z_flat - (a_mean[:, 0] + a_mean[:, 1] * x_raw_flat)
        standardized_residuals = residuals / sigma_t_mean
        
        tvp_results['standardized_residuals'] = standardized_residuals
        tvp_results['residuals'] = residuals
        tvp_results['sigma_t_mean'] = sigma_t_mean
        
        return {
            'results': tvp_results,
            'correlation': correlation,
            'corr_low': corr_low,
            'corr_up': corr_up,
            'model': tvp_model
        }
    
    def run_bekk_garch(self):
        """Запуск BEKK-GARCH модели"""
        print("\nЗапуск BEKK-GARCH модели...")
        
        # Подготовка доходностей (центрирование)
        returns = np.column_stack((self.data['xle_growth'], self.data['xlk_growth']))
        returns = returns - returns.mean(axis=0)
        
        bekk = BEKKGARCH()
        bekk_results = bekk.fit(returns)
        
        # Корреляции уже вычислены внутри fit
        bekk_corr = bekk_results['conditional_correlations']
        
        print(f"Оценённые параметры BEKK: alpha = {bekk_results['alpha']:.4f}, beta = {bekk_results['beta']:.4f}")
        
        return {
            'correlation': bekk_corr,
            'params': bekk_results['params'],
            'alpha': bekk_results['alpha'],
            'beta': bekk_results['beta']
        }
    
    def calculate_rolling_correlation(self):
        """Расчёт скользящей корреляции"""
        print("\nРасчёт скользящей корреляции...")
        
        rolling_corr = DataProcessor.calculate_rolling_correlation(
            self.data['z'],
            self.data['x_raw'],
            window=self.config.ROLLING_WINDOW
        )
        
        return rolling_corr
    
    def plot_results(self, tvp_results, bekk_results, rolling_corr):
        """Визуализация результатов (два графика: исходные данные и корреляции)"""
        colors = self.config.COLORS
        
        fig, axes = plt.subplots(2, 1, figsize=(15, 10))
        
        # 1. Исходные доходности
        ax1 = axes[0]
        ax1.plot(self.data['dates'], self.data['xle_growth'], 
                label='XLE (Энергетика), %', 
                color=colors['xle'], alpha=0.7)
        ax1.plot(self.data['dates'], self.data['xlk_growth'], 
                label='XLK (Технологии), %', 
                color=colors['xlk'], alpha=0.7)
        ax1.set_ylabel('Изменение, %')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        ax1.set_title('Динамика процентных изменений (доходностей)')
        
        # 2. Корреляции
        ax2 = axes[1]
        
        # TVP алгоритм
        ax2.plot(self.data['dates'], tvp_results['correlation'], 
                label='Предложенный алгоритм', 
                color=colors['correlation_tvp'], linewidth=2)
        ax2.fill_between(self.data['dates'], 
                        tvp_results['corr_low'], 
                        tvp_results['corr_up'], 
                        alpha=0.2, color=colors['confidence_interval'], 
                        label='95% ДИ (Предложенный алгоритм)')
        
        # BEKK-GARCH
        ax2.plot(self.data['dates'], bekk_results['correlation'][:len(self.data['dates'])], 
                label='BEKK-GARCH', 
                color=colors['correlation_bekk'], linestyle='--', linewidth=1.5)
        
        # Скользящая корреляция
        ax2.plot(self.data['dates'], rolling_corr, 
                label=f'Скользящее окно (ширина={self.config.ROLLING_WINDOW})', 
                color=colors['correlation_rolling'], linestyle=':', linewidth=1.5)
        
        ax2.set_ylabel('Корреляция')
        ax2.set_xlabel('Дата')
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)
        ax2.set_title('Динамическая корреляция между XLE и XLK')
        ax2.set_ylim(-1.1, 1.1)
        
        # Горизонтальная линия на нуле
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
        
        plt.tight_layout()
        return fig
    
    def plot_standardized_residuals(self, tvp_results):
        """Визуализация стандартизированных остатков"""
        colors = self.config.COLORS
        
        fig, axes = plt.subplots(2, 1, figsize=(15, 8))
        
        # 1. Стандартизированные остатки во времени
        ax1 = axes[0]
        standardized_residuals = tvp_results['results']['standardized_residuals']
        
        ax1.plot(self.data['dates'], standardized_residuals, 
                label='Стандартизированные остатки', 
                color=colors['correlation_tvp'], alpha=0.7, linewidth=1)
        
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
        ax1.axhline(y=2, color='red', linestyle='--', linewidth=0.8, alpha=0.5, label='±2σ')
        ax1.axhline(y=-2, color='red', linestyle='--', linewidth=0.8, alpha=0.5)
        
        ax1.set_ylabel('Стандартизированные остатки')
        ax1.set_title('Стандартизированные остатки: (z - a*x) / σ_t')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        
        # 2. Гистограмма остатков
        ax2 = axes[1]
        ax2.hist(standardized_residuals, bins=30, alpha=0.7, 
                color=colors['correlation_tvp'], edgecolor='black')
        
        # Наложение нормального распределения
        from scipy.stats import norm
        xmin, xmax = ax2.get_xlim()
        x = np.linspace(xmin, xmax, 100)
        p = norm.pdf(x, 0, 1)
        ax2.plot(x, p, 'k', linewidth=2, label='N(0,1)')
        
        ax2.set_xlabel('Стандартизированные остатки')
        ax2.set_ylabel('Частота')
        ax2.set_title('Распределение стандартизированных остатков')
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def test_normality(self, standardized_residuals):
        """Тесты на нормальность стандартизированных остатков"""
        print("\n" + "=" * 70)
        print("ТЕСТЫ НА НОРМАЛЬНОСТЬ СТАНДАРТИЗИРОВАННЫХ ОСТАТКОВ")
        print("=" * 70)
        
        from scipy import stats
        
        # Основные статистики
        mean_val = np.mean(standardized_residuals)
        std_val = np.std(standardized_residuals)
        skew_val = stats.skew(standardized_residuals)
        kurt_val = stats.kurtosis(standardized_residuals)
        
        print("Основные статистики:")
        print(f"  Среднее: {mean_val:.4f} (ожидаемое: 0.000)")
        print(f"  Стандартное отклонение: {std_val:.4f} (ожидаемое: 1.000)")
        print(f"  Асимметрия: {skew_val:.4f} (ожидаемое: 0.000)")
        print(f"  Эксцесс: {kurt_val:.4f} (ожидаемое: 0.000)")
        
        # Тест Шапиро-Уилка (для выборок до 5000)
        n = len(standardized_residuals)
        if n <= 5000:
            shapiro_stat, shapiro_p = stats.shapiro(standardized_residuals)
            print(f"\nТест Шапиро-Уилка:")
            print(f"  Статистика: {shapiro_stat:.4f}")
            print(f"  p-значение: {shapiro_p:.4e}")
            print(f"  Нормальность: {'ДА' if shapiro_p > 0.05 else 'НЕТ'} (α=0.05)")
        
        # Тест Харке-Бера
        jb_stat, jb_p = stats.jarque_bera(standardized_residuals)
        print(f"\nТест Харке-Бера:")
        print(f"  Статистика: {jb_stat:.4f}")
        print(f"  p-значение: {jb_p:.4e}")
        print(f"  Нормальность: {'ДА' if jb_p > 0.05 else 'НЕТ'} (α=0.05)")
        
        # Тест Колмогорова-Смирнова
        ks_stat, ks_p = stats.kstest(standardized_residuals, 'norm')
        print(f"\nТест Колмогорова-Смирнова:")
        print(f"  Статистика: {ks_stat:.4f}")
        print(f"  p-значение: {ks_p:.4e}")
        print(f"  Нормальность: {'ДА' if ks_p > 0.05 else 'НЕТ'} (α=0.05)")
        
        # Доля наблюдений за пределами ±2σ и ±3σ
        outside_2sigma = np.sum(np.abs(standardized_residuals) > 2) / n * 100
        outside_3sigma = np.sum(np.abs(standardized_residuals) > 3) / n * 100
        
        print(f"\nПроверка эмпирического правила:")
        print(f"  Наблюдения вне ±2σ: {outside_2sigma:.2f}% (ожидаемо: ~5%)")
        print(f"  Наблюдения вне ±3σ: {outside_3sigma:.2f}% (ожидаемо: ~0.3%)")
        
        # Статистика Q-Q графика (коэффициент корреляции)
        from scipy.stats import probplot
        _, (slope, intercept, r) = probplot(standardized_residuals, dist="norm", plot=None, fit=True)
        print(f"\nСтатистика Q-Q графика:")
        print(f"  Коэффициент корреляции: {r:.4f}")
        print(f"  Качество аппроксимации: {'ХОРОШЕЕ' if r > 0.99 else 'УДОВЛЕТВОРИТЕЛЬНОЕ' if r > 0.98 else 'ПЛОХОЕ'}")
        
        return {
            'shapiro': (shapiro_stat, shapiro_p) if n <= 5000 else None,
            'jarque_bera': (jb_stat, jb_p),
            'kolmogorov_smirnov': (ks_stat, ks_p),
            'mean': mean_val,
            'std': std_val,
            'skewness': skew_val,
            'kurtosis': kurt_val,
            'outside_2sigma': outside_2sigma,
            'outside_3sigma': outside_3sigma,
            'qq_correlation': r
        }
    
    def calculate_metrics(self, tvp_corr, bekk_corr, rolling_corr):
        """Расчёт описательных метрик для корреляций"""
        min_len = min(len(tvp_corr), len(bekk_corr), len(rolling_corr))
        
        metrics = {
            'TVP алгоритм': {
                'средняя корреляция': np.mean(tvp_corr[:min_len]),
                'стандартное отклонение': np.std(tvp_corr[:min_len]),
                'минимум': np.min(tvp_corr[:min_len]),
                'максимум': np.max(tvp_corr[:min_len]),
                'доля положительных (%)': np.mean(tvp_corr[:min_len] > 0) * 100
            },
            'BEKK-GARCH': {
                'средняя корреляция': np.mean(bekk_corr[:min_len]),
                'стандартное отклонение': np.std(bekk_corr[:min_len]),
                'минимум': np.min(bekk_corr[:min_len]),
                'максимум': np.max(bekk_corr[:min_len]),
                'доля положительных (%)': np.mean(bekk_corr[:min_len] > 0) * 100
            },
            'Скользящее окно': {
                'средняя корреляция': np.mean(rolling_corr[:min_len]),
                'стандартное отклонение': np.std(rolling_corr[:min_len]),
                'минимум': np.min(rolling_corr[:min_len]),
                'максимум': np.max(rolling_corr[:min_len]),
                'доля положительных (%)': np.mean(rolling_corr[:min_len] > 0) * 100
            }
        }
        
        return metrics
    
    def save_results(self, tvp_results, bekk_results, rolling_corr, output_dir='results/etf'):
        """Сохранение результатов"""
        import os
        import json
        from datetime import datetime
        
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(f'{output_dir}/plots', exist_ok=True)
        os.makedirs(f'{output_dir}/data', exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Сохранение корреляций
        corr_df = pd.DataFrame({
            'date': self.data['dates'],
            'tvp_correlation': tvp_results['correlation'],
            'tvp_lower_ci': tvp_results['corr_low'],
            'tvp_upper_ci': tvp_results['corr_up'],
            'bekk_correlation': bekk_results['correlation'][:len(self.data['dates'])],
            'rolling_correlation': rolling_corr
        })
        corr_df.to_csv(f'{output_dir}/data/correlations_{timestamp}.csv', index=False)
        
        # Сохранение остатков
        residuals_df = pd.DataFrame({
            'date': self.data['dates'],
            'standardized_residuals': tvp_results['results']['standardized_residuals'],
            'residuals': tvp_results['results']['residuals'],
            'sigma_t': tvp_results['results']['sigma_t_mean']
        })
        residuals_df.to_csv(f'{output_dir}/data/residuals_{timestamp}.csv', index=False)
        
        # Сохранение метрик
        metrics = self.calculate_metrics(
            tvp_results['correlation'],
            bekk_results['correlation'],
            rolling_corr
        )
        with open(f'{output_dir}/data/metrics_{timestamp}.json', 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        
        # Сохранение параметров BEKK
        bekk_params = {
            'alpha': bekk_results['alpha'],
            'beta': bekk_results['beta'],
            'full_params': bekk_results['params'].tolist()
        }
        with open(f'{output_dir}/data/bekk_params_{timestamp}.json', 'w', encoding='utf-8') as f:
            json.dump(bekk_params, f, indent=2, ensure_ascii=False)
        
        print(f"\nРезультаты сохранены в {output_dir}/")
        print(f"  - Корреляции: {output_dir}/data/correlations_{timestamp}.csv")
        print(f"  - Остатки: {output_dir}/data/residuals_{timestamp}.csv")
        print(f"  - Метрики: {output_dir}/data/metrics_{timestamp}.json")
        print(f"  - Параметры BEKK: {output_dir}/data/bekk_params_{timestamp}.json")
    
    def run_full_experiment(self):
        """Запуск полного эксперимента"""
        print("=" * 70)
        print("ЭКСПЕРИМЕНТ: КОРРЕЛЯЦИЯ МЕЖДУ ETF XLE (ЭНЕРГЕТИКА) И XLK (ТЕХНОЛОГИИ)")
        print("=" * 70)
        
        # 1. Загрузка данных
        self.load_and_prepare_data()
        
        # 2. Визуализация исходных данных
        fig_raw = DataProcessor.plot_raw_data(self.data)
        fig_raw.savefig('etf_raw_data.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 3. Запуск TVP алгоритма
        tvp_results = self.run_tvp_algorithm()
        
        # 4. Тесты на нормальность остатков
        normality_results = self.test_normality(tvp_results['results']['standardized_residuals'])
        
        # 5. Визуализация остатков
        print("\nВизуализация стандартизированных остатков...")
        fig_residuals = self.plot_standardized_residuals(tvp_results)
        fig_residuals.savefig('etf_standardized_residuals.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 6. Запуск BEKK-GARCH
        bekk_results = self.run_bekk_garch()
        
        # 7. Расчёт скользящей корреляции
        rolling_corr = self.calculate_rolling_correlation()
        
        # 8. Визуализация результатов
        fig_results = self.plot_results(tvp_results, bekk_results, rolling_corr)
        fig_results.savefig('etf_correlation_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 9. Расчёт и вывод метрик
        metrics = self.calculate_metrics(
            tvp_results['correlation'],
            bekk_results['correlation'],
            rolling_corr
        )
        
        print("\n" + "=" * 70)
        print("МЕТРИКИ КОРРЕЛЯЦИЙ")
        print("=" * 70)
        
        for method, values in metrics.items():
            print(f"\n{method}:")
            print(f"  Средняя корреляция: {values['средняя корреляция']:.4f}")
            print(f"  Стандартное отклонение: {values['стандартное отклонение']:.4f}")
            print(f"  Минимум: {values['минимум']:.4f}")
            print(f"  Максимум: {values['максимум']:.4f}")
            print(f"  Доля положительных значений: {values['доля положительных (%)']:.1f}%")
        
        # 10. Сохранение результатов
        self.save_results(tvp_results, bekk_results, rolling_corr)
        
        print("\n" + "=" * 70)
        print("ЭКСПЕРИМЕНТ ЗАВЕРШЁН")
        print("=" * 70)
        
        return {
            'data': self.data,
            'tvp_results': tvp_results,
            'normality_results': normality_results,
            'bekk_results': bekk_results,
            'rolling_corr': rolling_corr,
            'metrics': metrics
        }


def main():
    """Главная функция"""
    config = ETFConfig()
    experiment = ETFExperiment(config)
    results = experiment.run_full_experiment()
    return results


if __name__ == "__main__":
    results = main()
