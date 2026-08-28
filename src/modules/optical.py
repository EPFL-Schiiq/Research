import numpy as np
from modules import parameters as param


def get_noise(sensitivity_Hz):
    B_noise = sensitivity_Hz * np.sqrt(param.df)
    return B_noise

def get_signal(N_tot, vol, B_0, eta):
    omega_0 = param.gamma * B_0
    
    # Nuclear magnetization M (Amperes/meter)
    # Derived from Curie's Law for nuclear spins
    M = (N_tot / vol) * param.gamma * (param.hbar**2) * param.I * (param.I + 1) * omega_0 / (3 * param.k_B * param.T)
    
    B_sig = eta * param.mu0 * M

    return B_sig

def SNR_Optical(B_sig, B_noise):
    return B_sig / B_noise