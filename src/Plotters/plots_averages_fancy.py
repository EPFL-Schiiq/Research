import os
import numpy as np
import matplotlib.pyplot as plt
from modules import parameters as param
from modules import inductive as ind
from modules import optical as op
from Plotters import smart_annotate


def plot_avg_sensitivity_vs_B(save, show):
    B_sweep = np.linspace(0.01, 3.0, 500)
    N_nuclei = 6.7e28

    sensitivities = [param.bad_sensitivity, param.sensitivity, param.good_sensitivity, param.best_sensitivity, param.lim_sensitivity]
    colours       = ['red', 'orange', 'green', 'blue', 'purple']

    # --- Inductive average (once, across all capillaries) ---
    SNR_ind_all_B = []
    for i in range(len(param.d_o)):
        vol   = param.volume[i]
        N_tot = N_nuclei * vol
        V_n   = ind.get_noise(param.R_RF[i])
        SNR_ind_all_B.append(ind.SNR_Inductive(ind.get_signal(param.n_density[i], N_tot, B_sweep), V_n))
    SNR_ind_avg_B = np.mean(SNR_ind_all_B, axis=0)

    fig, ax = plt.subplots(figsize=(9, 6))

    for sensitivity, colour in zip(sensitivities, colours):
        SNR_op_all_B = []
        for i in range(len(param.d_o)):
            vol   = param.volume[i]
            N_tot = N_nuclei * vol
            B_noise = op.get_noise(sensitivity)
            SNR_op_all_B.append(op.SNR_Optical(op.get_signal(N_tot, vol, B_sweep, param.eta), B_noise))
        SNR_op_avg_B = np.mean(SNR_op_all_B, axis=0)

        ax.plot(B_sweep, SNR_op_avg_B, color=colour, lw=2, label=f"{sensitivity * 1e15:g}")

        # Crossover on averaged curves
        diff = SNR_ind_avg_B - SNR_op_avg_B
        sc   = np.where(np.diff(np.sign(diff)) != 0)[0]
        if len(sc) > 0:
            idx0   = sc[0]
            x1, x2 = B_sweep[idx0], B_sweep[idx0 + 1]
            y1, y2 = diff[idx0], diff[idx0 + 1]
            B_cross = x1 - y1 * (x2 - x1) / (y2 - y1)
            SNR_c   = np.interp(B_cross, B_sweep, SNR_ind_avg_B)
            ax.scatter(B_cross, SNR_c, color=colour, s=55, zorder=5)
            smart_annotate.smart_annotate(ax, B_cross, SNR_c, f"{B_cross:.3f} T", color=colour, fontsize=10)

    ax.plot(B_sweep, SNR_ind_avg_B, color='black', lw=2.5, label='Inductive')

    ax.set_title(r"Average, sensitivity in fT/$\sqrt{\mathrm{Hz}}$", fontsize=14)
    ax.set_xlabel(r"$B_0$ [T]", fontsize=14)
    ax.set_ylabel("SNR", fontsize=14)
    ax.set_yscale('log')
    ax.grid(True, which='major', linestyle='--', alpha=0.7)
    ax.legend(fontsize=11, loc='best')
    ax.tick_params(axis='both', which='major', direction='in', labelsize=12, width=1.5, length=6)
    ax.tick_params(axis='both', which='minor', direction='in', labelsize=10, width=1,   length=4)

    plt.tight_layout()

    if save:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        save_dir   = os.path.join(script_dir, "..", "..", "Plots", "averages")
        os.makedirs(save_dir, exist_ok=True)
        filepath   = os.path.join(save_dir, "avg_sensitivity_vs_B.pdf")
        plt.savefig(filepath, format='pdf', dpi=300)
        print(f"Saved plot to {filepath}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_avg_sensitivity_vs_N(save, show):
    B0       = 1.0
    N_sweep  = np.logspace(15, 23, 500)
    N_nuclei = 6.7e28

    sensitivities = [param.bad_sensitivity, param.sensitivity, param.good_sensitivity, param.best_sensitivity, param.lim_sensitivity]
    colours       = ['red', 'orange', 'green', 'blue', 'purple']

    # --- Inductive average (once) ---
    SNR_ind_all_N = []
    for i in range(len(param.d_o)):
        vol = param.volume[i]
        V_n = ind.get_noise(param.R_RF[i])
        SNR_ind_all_N.append(ind.SNR_Inductive(ind.get_signal(param.n_density[i], N_sweep, B0), V_n))
    SNR_ind_avg_N = np.mean(SNR_ind_all_N, axis=0)

    fig, ax = plt.subplots(figsize=(9, 6))

    ratio_lines = []

    for sensitivity, colour in zip(sensitivities, colours):
        SNR_op_all_N = []
        for i in range(len(param.d_o)):
            vol     = param.volume[i]
            B_noise = op.get_noise(sensitivity)
            SNR_op_all_N.append(op.SNR_Optical(op.get_signal(N_sweep, vol, B0, param.eta), B_noise))
        SNR_op_avg_N = np.mean(SNR_op_all_N, axis=0)

        ax.plot(N_sweep, SNR_op_avg_N, color=colour, lw=2, label=f"{sensitivity * 1e15:g}")

        ratio = np.median(SNR_ind_avg_N / SNR_op_avg_N)
        ratio_lines.append((f"$SNR_{{ind}}/SNR_{{opt}}$ = {ratio:.2f}", colour))

    ax.plot(N_sweep, SNR_ind_avg_N, color='black', lw=2.5, label='Inductive')

    # Stacked ratio annotations, bottom-right
    for k, (text, colour) in enumerate(reversed(ratio_lines)):
        ax.annotate(text, xy=(0.95, 0.04 + k * 0.06), xycoords='axes fraction',
                    fontsize=10, color=colour, ha='right', va='bottom',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.6, pad=1))

    ax.set_title(r"Average, sensitivity in fT/$\sqrt{\mathrm{Hz}}$", fontsize=14)
    ax.set_xlabel(r"Total Number of Spins ($N_{total}$)", fontsize=14)
    ax.set_ylabel("SNR", fontsize=14)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, which='major', linestyle='--', alpha=0.7)
    ax.legend(fontsize=11, loc='best')
    ax.tick_params(axis='both', which='major', direction='in', labelsize=12, width=1.5, length=6)
    ax.tick_params(axis='both', which='minor', direction='in', labelsize=10, width=1,   length=4)

    plt.tight_layout()

    if save:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        save_dir   = os.path.join(script_dir, "..", "..", "Plots", "averages")
        os.makedirs(save_dir, exist_ok=True)
        filepath   = os.path.join(save_dir, "avg_sensitivity_vs_N.pdf")
        plt.savefig(filepath, format='pdf', dpi=300)
        print(f"Saved plot to {filepath}")

    if show:
        plt.show()
    else:
        plt.close(fig)



def plot_avg_eta_vs_B(save, show):
    B_sweep  = np.linspace(0.01, 3.0, 500)
    N_nuclei = 6.7e28

    eta_list = [param.eta_remote_far, param.eta_remote, param.eta_realisitc, param.eta, param.eta_ideal]
    colours  = ['red', 'orange', 'green', 'blue', 'purple']

    # --- Inductive average (once) ---
    SNR_ind_all_B = []
    for i in range(len(param.d_o)):
        vol   = param.volume[i]
        N_tot = N_nuclei * vol
        V_n   = ind.get_noise(param.R_RF[i])
        SNR_ind_all_B.append(ind.SNR_Inductive(ind.get_signal(param.n_density[i], N_tot, B_sweep), V_n))
    SNR_ind_avg_B = np.mean(SNR_ind_all_B, axis=0)

    fig, ax = plt.subplots(figsize=(9, 6))

    for eta, colour in zip(eta_list, colours):
        SNR_op_all_B = []
        for i in range(len(param.d_o)):
            vol     = param.volume[i]
            N_tot   = N_nuclei * vol
            B_noise = op.get_noise(param.sensitivity)
            SNR_op_all_B.append(op.SNR_Optical(op.get_signal(N_tot, vol, B_sweep, eta=eta), B_noise))
        SNR_op_avg_B = np.mean(SNR_op_all_B, axis=0)

        ax.plot(B_sweep, SNR_op_avg_B, lw=2, color=colour, label=rf"$\eta={eta}$")

        diff = SNR_ind_avg_B - SNR_op_avg_B
        sc   = np.where(np.diff(np.sign(diff)) != 0)[0]
        if len(sc) > 0:
            idx0    = sc[0]
            x1, x2  = B_sweep[idx0], B_sweep[idx0 + 1]
            y1, y2  = diff[idx0], diff[idx0 + 1]
            B_cross = x1 - y1 * (x2 - x1) / (y2 - y1)
            SNR_c   = np.interp(B_cross, B_sweep, SNR_ind_avg_B)
            ax.scatter(B_cross, SNR_c, color=colour, s=55, zorder=5)
            smart_annotate.smart_annotate(ax, B_cross, SNR_c, f"{B_cross:.3f} T", color=colour, fontsize=10)

    ax.plot(B_sweep, SNR_ind_avg_B, color='black', lw=2.5, label='Inductive')

    ax.set_title(r"Average, with filling factor $\eta$", fontsize=14)
    ax.set_xlabel(r"$B_0$ [T]", fontsize=14)
    ax.set_ylabel("SNR", fontsize=14)
    ax.set_yscale('log')
    ax.grid(True, which='major', linestyle='--', alpha=0.7)
    ax.legend(fontsize=11, loc='best')
    ax.tick_params(axis='both', which='major', direction='in', labelsize=12, width=1.5, length=6)
    ax.tick_params(axis='both', which='minor', direction='in', labelsize=10, width=1,   length=4)

    plt.tight_layout()

    if save:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        save_dir   = os.path.join(script_dir, "..", "..", "Plots", "averages")
        os.makedirs(save_dir, exist_ok=True)
        filepath   = os.path.join(save_dir, "avg_eta_vs_B.pdf")
        plt.savefig(filepath, format='pdf', dpi=300)
        print(f"Saved plot to {filepath}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_avg_eta_vs_N(save, show):
    B0       = 1.0
    N_sweep  = np.logspace(15, 23, 500)
    N_nuclei = 6.7e28

    eta_list = [param.eta_remote_far, param.eta_remote, param.eta_realisitc, param.eta, param.eta_ideal]
    colours  = ['red', 'orange', 'green', 'blue', 'purple']

    # --- Inductive average (once) ---
    SNR_ind_all_N = []
    for i in range(len(param.d_o)):
        vol = param.volume[i]
        V_n = ind.get_noise(param.R_RF[i])
        SNR_ind_all_N.append(ind.SNR_Inductive(ind.get_signal(param.n_density[i], N_sweep, B0), V_n))
    SNR_ind_avg_N = np.mean(SNR_ind_all_N, axis=0)

    fig, ax = plt.subplots(figsize=(9, 6))

    ratio_lines = []

    for eta, colour in zip(eta_list, colours):
        SNR_op_all_N = []
        for i in range(len(param.d_o)):
            vol     = param.volume[i]
            B_noise = op.get_noise(param.sensitivity)
            SNR_op_all_N.append(op.SNR_Optical(op.get_signal(N_sweep, vol, B0, eta=eta), B_noise))
        SNR_op_avg_N = np.mean(SNR_op_all_N, axis=0)

        ax.plot(N_sweep, SNR_op_avg_N, lw=2, color=colour, label=rf"$\eta={eta}$")

        ratio = np.median(SNR_ind_avg_N / SNR_op_avg_N)
        ratio_lines.append((rf"$SNR_{{ind}}/SNR_{{opt}}$ = {ratio:.2f}", colour))

    ax.plot(N_sweep, SNR_ind_avg_N, color='black', lw=2.5, label='Inductive')

    for k, (text, colour) in enumerate(reversed(ratio_lines)):
        ax.annotate(text, xy=(0.95, 0.04 + k * 0.06), xycoords='axes fraction',
                    fontsize=10, color=colour, ha='right', va='bottom',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.6, pad=1))

    ax.set_title(r"Average, with filling factor $\eta$", fontsize=14)
    ax.set_xlabel(r"Total Number of Spins ($N_{total}$)", fontsize=14)
    ax.set_ylabel("SNR", fontsize=14)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, which='major', linestyle='--', alpha=0.7)
    ax.legend(fontsize=11, loc='best')
    ax.tick_params(axis='both', which='major', direction='in', labelsize=12, width=1.5, length=6)
    ax.tick_params(axis='both', which='minor', direction='in', labelsize=10, width=1,   length=4)

    plt.tight_layout()

    if save:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        save_dir   = os.path.join(script_dir, "..", "..", "Plots", "averages")
        os.makedirs(save_dir, exist_ok=True)
        filepath   = os.path.join(save_dir, "avg_eta_vs_N.pdf")
        plt.savefig(filepath, format='pdf', dpi=300)
        print(f"Saved plot to {filepath}")

    if show:
        plt.show()
    else:
        plt.close(fig)