import numpy as np

gamma = 2 * np.pi * 42.577478461e6
hbar = 1.054571817e-34
I = 1/2
k_B = 1.380649e-23
mu0 = 4 * np.pi * pow(10, -7)

T = 297
df = 500 
N_nuclei = 6.7e28

eta = 0.3
eta_ideal = 1
eta_realisitc = 0.1
eta_remote = 0.01
eta_remote_far = 0.001

sensitivity = 7e-15
good_sensitivity = 1e-15
best_sensitivity = 0.5e-15
lim_sensitivity = 0.01e-15
bad_sensitivity = 80e-15

d_i = [0.7, 1.3, 1.6, 2.1, 2.4, 3.7, 3.45, 4.2]
d_o = [1, 1.7, 2, 2.5, 3, 4, 4.25, 5]

k_0 = 1
n_turns = [4.67, 8.67, 13.33, 16.67, 20.00, 26.67, 28.33, 33.33]
n_density = np.array(n_turns)/5e-3

R_RF = [0.010, 0.036, 0.055, 0.096, 0.125, 0.305, 0.264, 0.396]          # Ω
volume = np.array([0.27, 1.73, 6.28, 12.27, 21.21, 50.27, 60.29, 98.17])*1e-9              # μLm to m^3
