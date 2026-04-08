# bekk_garch.py
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import solve_discrete_lyapunov

class BEKKGARCH:
    """
    Скалярная модель BEKK(1,1) для двумерных временных рядов.
    H_t = Omega * Omega' + alpha * (r_{t-1} r_{t-1}') + beta * H_{t-1}
    с скалярными параметрами alpha, beta (оба неотрицательны) и нижнетреугольной Omega.
    """

    def __init__(self):
        pass

    @staticmethod
    def _omega_from_params(params):
        """Восстановление нижнетреугольной Omega из трёх параметров."""
        w11, w21, w22 = params[:3]
        return np.array([[w11, 0.0], [w21, w22]])

    @staticmethod
    def _log_likelihood(params, returns):
        """
        Отрицательная логарифмическая правдоподобность для двумерной нормальной BEKK.
        params: [w11, w21, w22, alpha, beta]
        returns: массив T x 2 (предварительно центрированные доходности)
        """
        T = returns.shape[0]
        omega = BEKKGARCH._omega_from_params(params)
        OmegaOmegaT = omega @ omega.T
        alpha = params[3]
        beta = params[4]

        # Ограничения: alpha>=0, beta>=0, alpha+beta<1 (стационарность)
        if alpha < 0 or beta < 0 or alpha + beta >= 1.0:
            return 1e10

        H_t = OmegaOmegaT.copy()   # начальное H_1 = безусловная ковариация (приближённо)
        llf = 0.0
        for t in range(T):
            r_t = returns[t:t+1, :]   # 1x2
            try:
                det = np.linalg.det(H_t)
                if det <= 0:
                    return 1e10
                invH = np.linalg.inv(H_t)
                llf += -0.5 * (2 * np.log(2 * np.pi) + np.log(det) + (r_t @ invH @ r_t.T)[0,0])
            except np.linalg.LinAlgError:
                return 1e10

            # Обновление H_{t+1}
            r_outer = np.outer(returns[t], returns[t])
            H_t = OmegaOmegaT + alpha * r_outer + beta * H_t

        return -llf   # минимизируем отрицательное правдоподобие

    def fit(self, returns, verbose=False):
        """
        Оценка параметров скалярной BEKK.
        returns: массив T x 2 (доходности, желательно центрированные)
        Возвращает словарь с параметрами, условными ковариациями и корреляциями.
        """
        # Начальное приближение: Omega из безусловной ковариации, alpha=0.05, beta=0.9
        uncov = np.cov(returns.T)
        L = np.linalg.cholesky(uncov)          # разложение Холецкого
        w11_init = L[0,0]
        w21_init = L[1,0]
        w22_init = L[1,1]
        x0 = [w11_init, w21_init, w22_init, 0.05, 0.9]

        # Границы: Omega свободны, alpha и beta в (0,1), alpha+beta<1
        bounds = [(None, None), (None, None), (None, None), (1e-6, 0.999), (1e-6, 0.999)]

        # Ограничение: alpha + beta <= 0.999
        cons = {'type': 'ineq', 'fun': lambda x: 0.999 - x[3] - x[4]}

        opt = minimize(
            self._log_likelihood,
            x0,
            args=(returns,),
            bounds=bounds,
            constraints=cons,
            method='SLSQP',
            options={'maxiter': 500, 'ftol': 1e-8}
        )
        if not opt.success and verbose:
            print("Предупреждение оптимизации BEKK:", opt.message)

        params = opt.x
        omega = self._omega_from_params(params)
        OmegaOmegaT = omega @ omega.T
        alpha = params[3]
        beta = params[4]

        # Восстановление H_t и корреляций
        T = returns.shape[0]
        H = np.zeros((T, 2, 2))
        corr = np.zeros(T)
        H_t = OmegaOmegaT.copy()
        for t in range(T):
            H[t] = H_t
            # Корреляция
            d = np.sqrt(np.diag(H_t))
            if d[0] > 0 and d[1] > 0:
                corr[t] = H_t[0,1] / (d[0] * d[1])
            else:
                corr[t] = 0.0
            # Обновление
            r_outer = np.outer(returns[t], returns[t])
            H_t = OmegaOmegaT + alpha * r_outer + beta * H_t

        return {
            'params': params,
            'omega': omega,
            'alpha': alpha,
            'beta': beta,
            'conditional_covariances': H,
            'conditional_correlations': corr
        }
