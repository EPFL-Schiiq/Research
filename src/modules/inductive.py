import numpy as np
from modules import parameters as param

def get_noise(R_noise):
    V_n = np.sqrt(4 * param.k_B * param.T * R_noise * param.df)
    return V_n

def get_signal(n_coil, N_tot, B_0):
    omega_0 = param.gamma * B_0
    signal = (param.k_0 * param.mu0 * n_coil * N_tot * param.gamma * (param.hbar**2) * param.I * (param.I+1) * (omega_0**2)) / (3 * param.k_B * param.T)
    return signal

def SNR_Inductive(signal, V_n):
    return signal / V_n
