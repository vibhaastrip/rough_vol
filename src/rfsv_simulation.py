import numpy as np

def fgn_autocovariance(k, H):
    '''
    k --> lag
    H --> exponent
    '''
    return 0.5 * (abs(k+1)**(2*H) -2*abs(k)**(2*H) + abs(k-1)**(2*H))

def simulate_fgn(n, H, rng: np.random.Generator) -> np.ndarray:
    idx = np.arange(n)
    lag_matrix = np.abs(idx[:,None] - idx[None,:])
    Sigma = fgn_autocovariance(lag_matrix, H)

    L = np.linalg.cholesky(Sigma)
    z = rng.standard_normal(n)
    fgn = L @ z
    return fgn

def simulate_fou(n_days, H, alpha, nu, m, seed= None) ->np.ndarray:
    rng = np.random.default_rng(seed)
    dt = 1.0

    dW_H = simulate_fgn(n_days, H, rng)

    X = np.zeros(n_days)
    X[0] = m
    for t in range(1, n_days):
        X[t] = X[t-1] - alpha* (X[t-1] - m )*dt + nu * dW_H[t] * (dt**H)
    return X

def simulate_rfsv_sigma(n_days, H, alpha, nu, m, seed) ->np.ndarray:
    X = simulate_fou(n_days, H, alpha, nu, m, seed=seed)
    return np.exp(X)
