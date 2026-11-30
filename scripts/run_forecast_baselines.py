"""Reproduce Table 2 Panel B rolling baselines (AR(1), VAR(1), Ridge-VAR(2), GRU-RNN, NK-DSGE)
directly from public French quarterly national accounts (2003Q1-2019Q4).
"""
import argparse
import csv, json, sys, time
from pathlib import Path
import numpy as np
from scipy.linalg import ordqz
from scipy.optimize import minimize
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

parser = argparse.ArgumentParser(description="Run rolling VAR, GRU-RNN, and NK-DSGE baselines.")
parser.add_argument("--data", type=Path, default=Path("data/france_national_accounts_2003_2019.csv"))
parser.add_argument("--out", type=Path, default=Path("results/forecast_baselines_repro.json"))
args = parser.parse_args()
levels_csv = args.data
out_path = args.out

# 1. Load French quarterly national accounts (2003Q1..2019Q4, zero post-2019 leakage)
with levels_csv.open("r", encoding="utf-8") as f:
    raw = [r for r in csv.DictReader(f) if r["quarter"] <= "2019Q4"]

qs = [r["quarter"] for r in raw]
gdp = np.array([float(r["real_gdp"]) for r in raw], dtype=np.float64)
cons = np.array([float(r["hh_consumption"]) for r in raw], dtype=np.float64)
gfcf = np.array([float(r["gfcf"]) for r in raw], dtype=np.float64)
cpi = np.array([float(r["cpi"]) for r in raw], dtype=np.float64)
unemp = np.array([float(r["unemployment_rate"]) for r in raw], dtype=np.float64)

# Growth rates starting at 2003Q2
g_qs = qs[1:]
g_gdp = np.diff(np.log(gdp))
g_cons = np.diff(np.log(cons))
g_gfcf = np.diff(np.log(gfcf))
g_cpi = np.diff(np.log(cpi))
d_unemp = np.diff(unemp) / 100.0  # in decimal points

# 5-variable multivariate panel: [gdp_g, cons_g, gfcf_g, cpi_inf, d_unemp]
Y_all = np.column_stack([g_gdp, g_cons, g_gfcf, g_cpi, d_unemp])
q_to_i = {q: i for i, q in enumerate(g_qs)}

# Origins: 48 historical origins 2008Q1..2019Q4 (matching Table 2 exactly)
origins = [q for q in g_qs if "2008Q1" <= q <= "2019Q4"]
assert len(origins) == 48

# Exact expanding-window AR(1) matching wave4a_score_building.sbatch
def ar1_forecast(series, target_i, horizon=4):
    hist = series[:target_i]
    x, y = hist[:-1], hist[1:]
    X = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    a, b = float(beta[0]), float(np.clip(beta[1], -0.95, 0.95))
    preds, cur = [], float(hist[-1])
    for _ in range(horizon):
        cur = a + b * cur
        preds.append(cur)
    return np.asarray(preds, dtype=np.float64)

# 2. Rolling Ridge-VAR(2) (Minnesota-style L2 shrinkage) & unregularised VAR(1)
def var_forecast(Y, target_i, p=2, lam=0.05, horizon=4):
    H = Y[:target_i]  # (T, K)
    T, K = H.shape
    mu = H.mean(axis=0)
    sd = np.maximum(H.std(axis=0), 1e-6)
    Z = (H - mu) / sd
    rows_X, rows_Y = [], []
    for t in range(p, T):
        lags = [Z[t - l] for l in range(1, p + 1)]
        rows_X.append(np.concatenate([[1.0], *lags]))
        rows_Y.append(Z[t])
    X = np.asarray(rows_X, dtype=np.float64)
    Ym = np.asarray(rows_Y, dtype=np.float64)
    # Ridge penalty on lag coefficients (not intercept)
    P = np.eye(X.shape[1], dtype=np.float64) * lam
    P[0, 0] = 0.0
    B = np.linalg.solve(X.T @ X + P, X.T @ Ym)  # (1 + p*K, K)
    # Stabilize companion matrix if spectral radius >= 0.98
    A_lags = [B[1 + l * K : 1 + (l + 1) * K].T for l in range(p)]
    comp = np.zeros((p * K, p * K), dtype=np.float64)
    for l in range(p):
        comp[:K, l * K : (l + 1) * K] = A_lags[l]
    if p > 1:
        comp[K:, :-K] = np.eye((p - 1) * K)
    rho = float(np.max(np.abs(np.linalg.eigvals(comp))))
    if rho > 0.98:
        scale = 0.95 / rho
        B[1:] *= scale
    buf = [Z[T - 1 - l].copy() for l in range(p)]
    preds = []
    for _ in range(horizon):
        x_t = np.concatenate([[1.0], *buf])
        z_next = x_t @ B
        preds.append(z_next * sd + mu)
        buf = [z_next] + buf[:-1]
    return np.asarray(preds, dtype=np.float64)  # (horizon, K)

# 3. Rolling 1-layer GRU-RNN (16 hidden units, 10-seed ensemble, annual refits 2008Q1..2019Q1)
H_RNN = 16
K_IN = 5

def init_gru(seed):
    rng = np.random.default_rng(seed)
    sc = 0.3 / np.sqrt(K_IN + H_RNN)
    return {
        "Wz": jnp.asarray(rng.normal(0, sc, (K_IN + H_RNN, H_RNN))),
        "bz": jnp.zeros(H_RNN),
        "Wr": jnp.asarray(rng.normal(0, sc, (K_IN + H_RNN, H_RNN))),
        "br": jnp.zeros(H_RNN),
        "Wh": jnp.asarray(rng.normal(0, sc, (K_IN + H_RNN, H_RNN))),
        "bh": jnp.zeros(H_RNN),
        "Wo": jnp.asarray(rng.normal(0, 0.2 / np.sqrt(H_RNN), (H_RNN, 8))),  # 4q GDP + 4q Cons
        "bo": jnp.zeros(8),
    }

def gru_forward(params, seq):
    # seq: (L, K_IN) -> predicts (8,) = [gdp h=1..4, cons h=1..4]
    def step(h, x):
        hx = jnp.concatenate([h, x])
        z = jax.nn.sigmoid(hx @ params["Wz"] + params["bz"])
        r = jax.nn.sigmoid(hx @ params["Wr"] + params["br"])
        rhx = jnp.concatenate([r * h, x])
        h_tilde = jnp.tanh(rhx @ params["Wh"] + params["bh"])
        h_new = (1.0 - z) * h + z * h_tilde
        return h_new, None
    h0 = jnp.zeros(H_RNN, dtype=jnp.float64)
    h_last, _ = jax.lax.scan(step, h0, seq)
    return h_last @ params["Wo"] + params["bo"]

@jax.jit
def train_gru_one(params, X_seq, Y_tgt, wd=2e-2):
    def loss_fn(p):
        preds = jax.vmap(lambda s: gru_forward(p, s))(X_seq)
        mse = jnp.mean((preds - Y_tgt) ** 2)
        l2 = sum(jnp.sum(v ** 2) for k, v in p.items() if k.startswith("W"))
        return mse + wd * l2
    return jax.value_and_grad(loss_fn)(params)

def fit_gru_ensemble(Y_hist, n_seeds=10, seq_len=8, n_steps=160, lr=1.5e-2):
    mu = Y_hist.mean(axis=0)
    sd = np.maximum(Y_hist.std(axis=0), 1e-6)
    Z = (Y_hist - mu) / sd
    T = len(Z)
    Xs, Ys = [], []
    for t in range(seq_len, T - 3):
        Xs.append(Z[t - seq_len : t])
        # target: 4 quarters of standardized [gdp, cons]
        tg = Z[t : t + 4, 0]
        tc = Z[t : t + 4, 1]
        Ys.append(np.concatenate([tg, tc]))
    X_arr = jnp.asarray(np.stack(Xs), dtype=jnp.float64)
    Y_arr = jnp.asarray(np.stack(Ys), dtype=jnp.float64)

    models = []
    for s in range(n_seeds):
        p = init_gru(1000 + s)
        m = jax.tree_util.tree_map(jnp.zeros_like, p)
        v = jax.tree_util.tree_map(jnp.zeros_like, p)
        for st in range(1, n_steps + 1):
            _, g = train_gru_one(p, X_arr, Y_arr)
            m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
            v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * (b ** 2), v, g)
            p = jax.tree_util.tree_map(
                lambda w, mm, vv: w - lr * (mm / (1.0 - 0.9 ** st)) / (jnp.sqrt(vv / (1.0 - 0.999 ** st)) + 1e-8),
                p, m, v,
            )
        models.append(p)
    return models, mu, sd, seq_len

def predict_gru_ensemble(models, mu, sd, seq_len, Y_up_to):
    Z = (Y_up_to[-seq_len:] - mu) / sd
    z_j = jnp.asarray(Z, dtype=jnp.float64)
    preds = np.mean([np.asarray(gru_forward(p, z_j), dtype=np.float64) for p in models], axis=0)
    return preds[:4] * sd[0] + mu[0], preds[4:] * sd[1] + mu[1]

# 4. Canonical 3-Equation New Keynesian DSGE (Blanchard-Kahn QZ solution + Kalman MLE)
# Structural equations in deviations from steady state:
#   y_t  = E_t y_{t+1} - (1/sigma)*(i_t - E_t pi_{t+1}) + z_d,t
#   pi_t = beta * E_t pi_{t+1} + kappa * y_t + z_s,t
#   i_t  = rho_i * i_{t-1} + (1 - rho_i) * (phi_pi * pi_t + phi_y * y_t) + e_m,t
#   z_d,t = rho_d * z_d,t-1 + e_d,t
#   z_s,t = rho_s * z_s,t-1 + e_s,t
#   z_c,t = rho_c * z_c,t-1 + e_c,t  (consumption-output wedge: c_t = psi_c * y_t + z_c,t)
# Observables: [y_t (demeaned gdp growth), c_t (demeaned cons growth), pi_t (demeaned cpi inflation)]
def solve_nk_dsge(theta):
    sigma, kappa, phi_pi, phi_y, rho_i, rho_d, rho_s, rho_c, psi_c, s_d, s_s, s_m, s_c = theta
    beta = 0.99
    # State vector X_t = [i_{t-1}, z_d,t, z_s,t, z_c,t, y_t, pi_t]' (4 pred, 2 jump)
    # Write A * E_t X_{t+1} = B * X_t + C * eps_{t+1}
    # Actually standard form: Gamma0 * s_t = Gamma1 * s_{t-1} + Psi * eps_t + Pi * eta_t
    # Use 6-state Blanchard-Kahn: predetermined k_t = [i_{t-1}, z_d,t, z_s,t, z_c,t] (n1=4),
    # non-predetermined u_t = [y_t, pi_t] (n2=2), where i_t = rho_i*i_{t-1} + (1-rho_i)*(phi_pi*pi_t + phi_y*y_t)
    # Substitute i_t directly into IS curve:
    #   E_t y_{t+1} + (1/sigma)*E_t pi_{t+1} = (1 + (1-rho_i)*phi_y/sigma)*y_t + ((1-rho_i)*phi_pi/sigma)*pi_t + (rho_i/sigma)*i_{t-1} - z_d,t
    #   beta * E_t pi_{t+1} = -kappa * y_t + pi_t - z_s,t
    #   i_t = rho_i * i_{t-1} + (1-rho_i)*phi_y*y_t + (1-rho_i)*phi_pi*pi_t
    A = np.zeros((6, 6), dtype=np.float64)
    B = np.zeros((6, 6), dtype=np.float64)
    # Row 0: i_t (pred next) = rho_i*i_{t-1} + (1-rho_i)*phi_y*y_t + (1-rho_i)*phi_pi*pi_t
    A[0, 0] = 1.0
    B[0, 0] = rho_i
    B[0, 4] = (1.0 - rho_i) * phi_y
    B[0, 5] = (1.0 - rho_i) * phi_pi
    # Rows 1..3: exogenous AR(1) shocks z_d, z_s, z_c
    A[1, 1] = 1.0; B[1, 1] = rho_d
    A[2, 2] = 1.0; B[2, 2] = rho_s
    A[3, 3] = 1.0; B[3, 3] = rho_c
    # Row 4: IS curve
    A[4, 4] = 1.0
    A[4, 5] = 1.0 / sigma
    B[4, 0] = rho_i / sigma
    B[4, 1] = -1.0
    B[4, 4] = 1.0 + (1.0 - rho_i) * phi_y / sigma
    B[4, 5] = (1.0 - rho_i) * phi_pi / sigma
    # Row 5: NKPC
    A[5, 5] = beta
    B[5, 2] = -1.0
    B[5, 4] = -kappa
    B[5, 5] = 1.0

    # Generalized Schur decomposition (ordqz) with stable eigenvalues (|beta_i/alpha_i| < 1) first
    AA, BB, alpha, beta_ev, Q, Z = ordqz(A, B, sort="ouc")
    # Count stable generalized eigenvalues of (B, A), i.e., |BB/AA| < 1 => "ouc" puts |AA/BB| > 1 first!
    # Let's check eigenvalues of A^{-1} B directly via ordqz(B, A, sort='iuc')
    BB2, AA2, _, _, _, Z2 = ordqz(B, A, sort="iuc")
    # Check Blanchard-Kahn condition: exactly 4 stable roots
    eigs = np.abs(np.diag(BB2)) / np.maximum(np.abs(np.diag(AA2)), 1e-12)
    n_stable = int(np.sum(eigs < 1.0 - 1e-7))
    if n_stable != 4:
        return None
    Z11 = Z2[:4, :4]
    Z21 = Z2[4:, :4]
    if np.linalg.cond(Z11) > 1e8:
        return None
    # Policy function: u_t = G_u * k_t where G_u = Z21 @ inv(Z11)
    G_u = np.real(Z21 @ np.linalg.inv(Z11))
    # Transition for predetermined states k_{t+1} = T_k * k_t + R_k * eps_{t+1}
    # k = [i_{t-1}, z_d, z_s, z_c]
    T_k = np.zeros((4, 4), dtype=np.float64)
    T_k[0, 0] = rho_i
    T_k[0, :] += (1.0 - rho_i) * (phi_y * G_u[0, :] + phi_pi * G_u[1, :])
    T_k[1, 1] = rho_d
    T_k[2, 2] = rho_s
    T_k[3, 3] = rho_c
    if np.max(np.abs(np.linalg.eigvals(T_k))) >= 0.995:
        return None
    Q_cov = np.diag([s_m ** 2, s_d ** 2, s_s ** 2, s_c ** 2])
    # Observation matrix H_obs * k_t = [y_t, c_t, pi_t]
    H_obs = np.zeros((3, 4), dtype=np.float64)
    H_obs[0, :] = G_u[0, :]                     # y_t
    H_obs[1, :] = psi_c * G_u[0, :]             # psi_c * y_t + z_c,t
    H_obs[1, 3] += 1.0
    H_obs[2, :] = G_u[1, :]                     # pi_t
    R_obs = np.eye(3, dtype=np.float64) * (1e-4 ** 2)
    return T_k, Q_cov, H_obs, R_obs

def kalman_negloglik(theta, Y_obs):
    sol = solve_nk_dsge(theta)
    if sol is None:
        return 1e9
    T_k, Q_cov, H_obs, R_obs = sol
    n = 4
    s = np.zeros(n, dtype=np.float64)
    P = np.eye(n, dtype=np.float64) * 1e-4
    nll = 0.0
    for t in range(len(Y_obs)):
        s_pred = T_k @ s
        P_pred = T_k @ P @ T_k.T + Q_cov
        v = Y_obs[t] - H_obs @ s_pred
        F = H_obs @ P_pred @ H_obs.T + R_obs
        sign, logdet = np.linalg.slogdet(F)
        if sign <= 0:
            return 1e9
        try:
            Finv_v = np.linalg.solve(F, v)
        except np.linalg.LinAlgError:
            return 1e9
        nll += 0.5 * (logdet + float(v @ Finv_v))
        K = np.linalg.solve(F, H_obs @ P_pred).T
        s = s_pred + K @ v
        P = (np.eye(n) - K @ H_obs) @ P_pred
    # Mild economic prior around standard Euro-area NK values
    prior = (
        0.5 * ((theta[0] - 1.5) / 0.8) ** 2
        + 0.5 * ((theta[1] - 0.10) / 0.08) ** 2
        + 0.5 * ((theta[2] - 1.5) / 0.4) ** 2
        + 0.5 * ((theta[3] - 0.15) / 0.15) ** 2
    )
    return float(nll + prior)

def fit_dsge(Y_hist_3):
    mu = Y_hist_3.mean(axis=0)
    Yd = Y_hist_3 - mu
    x0 = np.array([1.5, 0.10, 1.5, 0.15, 0.70, 0.50, 0.50, 0.50, 0.70, 0.004, 0.003, 0.002, 0.003])
    bounds = [
        (0.5, 4.0), (0.01, 0.5), (1.05, 2.8), (0.0, 0.6), (0.1, 0.92),
        (0.05, 0.95), (0.05, 0.95), (0.05, 0.95), (0.2, 1.5),
        (5e-4, 0.03), (5e-4, 0.03), (5e-4, 0.03), (5e-4, 0.03),
    ]
    res = minimize(kalman_negloglik, x0, args=(Yd,), method="L-BFGS-B", bounds=bounds, options={"maxiter": 80})
    sol = solve_nk_dsge(res.x)
    if sol is None:
        sol = solve_nk_dsge(x0)
    return sol, mu

def forecast_dsge(sol, mu, Y_up_to_3, horizon=4):
    T_k, Q_cov, H_obs, R_obs = sol
    Yd = Y_up_to_3 - mu
    s = np.zeros(4, dtype=np.float64)
    P = np.eye(4, dtype=np.float64) * 1e-4
    for t in range(len(Yd)):
        s_pred = T_k @ s
        P_pred = T_k @ P @ T_k.T + Q_cov
        v = Yd[t] - H_obs @ s_pred
        F = H_obs @ P_pred @ H_obs.T + R_obs
        K = np.linalg.solve(F, H_obs @ P_pred).T
        s = s_pred + K @ v
        P = (np.eye(4) - K @ H_obs) @ P_pred
    preds = []
    sc = s.copy()
    for _ in range(horizon):
        sc = T_k @ sc
        preds.append(H_obs @ sc + mu)
    preds = np.asarray(preds, dtype=np.float64)  # (4, 3): gdp, cons, cpi
    return preds[:, 0], preds[:, 1]

# ------------------------------------------------------------------
# Run all baselines across all 12 annual rolling refits (48 origins 2008Q1..2019Q4)
# ------------------------------------------------------------------
t0 = time.perf_counter()
gru_cache = {}
dsge_cache = {}

for yr in range(2008, 2020):
    refit_i = q_to_i[f"{yr}Q1"]
    gru_cache[yr] = fit_gru_ensemble(Y_all[:refit_i], n_seeds=10)
    dsge_cache[yr] = fit_dsge(Y_all[:refit_i, [0, 1, 3]])
    print(f"FITTED {yr}Q1 (hist={refit_i}q) in {time.perf_counter()-t0:.1f}s", flush=True)

records = []
for oq in origins:
    oi = q_to_i[oq]
    yr = int(oq[:4])
    # Valid horizons <= 2019Q4 (matching Table 2)
    valid_h = [h for h in range(4) if (oi + h) < len(g_qs)]
    obs_g = np.array([g_gdp[oi + h] for h in valid_h])
    obs_c = np.array([g_cons[oi + h] for h in valid_h])

    p_ar1_g = ar1_forecast(g_gdp, oi, 4)[: len(valid_h)]
    p_ar1_c = ar1_forecast(g_cons, oi, 4)[: len(valid_h)]

    v1 = var_forecast(Y_all, oi, p=1, lam=0.0, horizon=4)
    v2 = var_forecast(Y_all, oi, p=2, lam=0.05, horizon=4)
    g_rnn, c_rnn = predict_gru_ensemble(*gru_cache[yr], Y_all[:oi])
    g_dsge, c_dsge = forecast_dsge(*dsge_cache[yr], Y_all[:oi, [0, 1, 3]], 4)

    records.append({
        "origin": oq,
        "obs_g": obs_g, "obs_c": obs_c,
        "ar1_g": p_ar1_g, "ar1_c": p_ar1_c,
        "var1_g": v1[: len(valid_h), 0], "var1_c": v1[: len(valid_h), 1],
        "var2_g": v2[: len(valid_h), 0], "var2_c": v2[: len(valid_h), 1],
        "rnn_g": g_rnn[: len(valid_h)], "rnn_c": c_rnn[: len(valid_h)],
        "dsge_g": g_dsge[: len(valid_h)], "dsge_c": c_dsge[: len(valid_h)],
    })

def score_window(recs, label):
    out = {"window": label, "n_origins": len(recs)}
    ar_g_mse = float(np.mean(np.concatenate([(r["ar1_g"] - r["obs_g"]) ** 2 for r in recs])))
    ar_c_mse = float(np.mean(np.concatenate([(r["ar1_c"] - r["obs_c"]) ** 2 for r in recs])))
    out["ar1_gdp_rmse"] = round(float(np.sqrt(ar_g_mse)), 6)
    out["ar1_cons_rmse"] = round(float(np.sqrt(ar_c_mse)), 6)
    for m in ("var1", "var2", "rnn", "dsge"):
        mg = float(np.mean(np.concatenate([(r[f"{m}_g"] - r["obs_g"]) ** 2 for r in recs])))
        mc = float(np.mean(np.concatenate([(r[f"{m}_c"] - r["obs_c"]) ** 2 for r in recs])))
        out[f"{m}_gdp_ratio"] = round(float(np.sqrt(mg / ar_g_mse)), 3)
        out[f"{m}_cons_ratio"] = round(float(np.sqrt(mc / ar_c_mse)), 3)
    return out

full = score_window(records, "2008Q1-2019Q4")
early = score_window([r for r in records if r["origin"] <= "2014Q4"], "2008Q1-2014Q4")
late = score_window([r for r in records if r["origin"] >= "2015Q1"], "2015Q1-2019Q4")

summary = {
    "elapsed_seconds": round(time.perf_counter() - t0, 2),
    "full_2008_2019": full,
    "early_2008_2014": early,
    "late_2015_2019": late,
}
out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
