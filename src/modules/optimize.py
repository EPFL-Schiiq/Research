import numpy as np
from scipy.optimize import differential_evolution
from modules import parameters as param
from modules import inductive as ind
from modules import optical as op


def objective_inductive(x, n_density_list, R_RF_list):
    B0, N_spins = x
    noise_ind = [ind.get_noise(r) for r in R_RF_list]
    signal_ind = [ind.get_signal(n, N_spins, B0) for n in n_density_list]
    SNR_ind = np.array([ind.SNR_Inductive(s, n) for s, n in zip(signal_ind, noise_ind)])
    global _last_snrs_ind
    _last_snrs_ind = SNR_ind.tolist() + [np.mean(SNR_ind)]
    return -np.mean(SNR_ind)   # scalar

# -------------------------------
# Optical objective (scalar)
# -------------------------------
def objective_optical(x, capillaries_volumes, n_density_list, R_RF_list):
    B0, N_spins, sensitivity_val, eta_val = x
    noise_op = op.get_noise(sensitivity_val)
    signal_op = [op.get_signal(N_spins, vol, B0, eta_val) for vol in capillaries_volumes]
    SNR_op = np.array([op.SNR_Optical(s, noise_op) for s in signal_op])
    global _last_snrs_op
    _last_snrs_op = SNR_op.tolist() + [np.mean(SNR_op)]
    return -np.mean(SNR_op)   # scalar

# -------------------------------
# Optimization bounds
# -------------------------------
bounds_ind = [(0.01, 3.0),          # B0
              (1e15, 1e23)]         # N_spins

bounds_opt = [(0.01, 3.0),          # B0
              (1e15, 1e23),         # N_spins
              (1e-17, 1e-12),       # sensitivity
              (0.001, 1.0)]         # eta

# -------------------------------
# Run optimizations
# -------------------------------
result_ind = differential_evolution(
    objective_inductive, bounds_ind,
    args=(param.n_density, param.R_RF),
    seed=42
)

result_opt = differential_evolution(
    objective_optical, bounds_opt,
    args=(param.volume, param.n_density, param.R_RF),
    seed=42
)

# -------------------------------
# Extract results
# -------------------------------
opt_params_ind = result_ind.x      # [B0, N]
opt_params_opt = result_opt.x      # [B0, N, sensitivity, eta]

# Re‑evaluate to fill global arrays (already filled inside the objectives, but call again for safety)
_ = objective_inductive(opt_params_ind, param.n_density, param.R_RF)
_ = objective_optical(opt_params_opt, param.volume, param.n_density, param.R_RF)

individual_snrs_ind = _last_snrs_ind[:-1]   # 8 values
individual_snrs_op = _last_snrs_op[:-1]     # 8 values
average_snr_ind = _last_snrs_ind[-1]        # 9th value
average_snr_op = _last_snrs_op[-1]          # 9th value

# -------------------------------
# Print results
# -------------------------------
print("===== INDUCTIVE DETECTION =====")
print(f"Optimal parameters: B0 = {opt_params_ind[0]:.3f} T, N = {opt_params_ind[1]:.2e} m⁻³")
print(f"Inductive SNR per capillary: {individual_snrs_ind}")
print(f"Average inductive SNR: {average_snr_ind:.3e}")

print("\n===== OPTICAL DETECTION =====")
print(f"Optimal parameters: B0 = {opt_params_opt[0]:.3f} T, N = {opt_params_opt[1]:.2e} m⁻³, "
      f"sensitivity = {opt_params_opt[2]:.2e} T/√Hz, eta = {opt_params_opt[3]:.3f}")
print(f"Optical SNR per capillary: {individual_snrs_op}")
print(f"Average optical SNR: {average_snr_op:.3e}")