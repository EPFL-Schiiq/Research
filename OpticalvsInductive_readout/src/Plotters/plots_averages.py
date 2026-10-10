import os
import numpy as np
import matplotlib.pyplot as plt
from modules import parameters as param
from modules import inductive as ind
from modules import optical as op
from Plotters import smart_annotate


def plot_avg_vs_B(save, show):
    B_sweep = np.linspace(0.01, 3.0, 500)

    SNR_ind_all, SNR_op_all = [], []
    crossovers = []

    for i in range(len(param.d_o)):
        vol     = param.volume[i]
        V_n     = ind.get_noise(param.R_RF[i])
        B_noise = op.get_noise(param.sensitivity)
        N_tot   = param.N_nuclei * vol

        SNR_ind_B = ind.SNR_Inductive(ind.get_signal(param.n_density[i], N_tot, B_sweep), V_n)
        SNR_op_B  = op.SNR_Optical(op.get_signal(N_tot, vol, B_sweep, param.eta), B_noise)

        SNR_ind_all.append(SNR_ind_B)
        SNR_op_all.append(SNR_op_B)

        diff = SNR_ind_B - SNR_op_B
        sc = np.where(np.diff(np.sign(diff)) != 0)[0]
        if len(sc) > 0:
            idx0 = sc[0]
            x1, x2 = B_sweep[idx0], B_sweep[idx0 + 1]
            y1, y2 = diff[idx0], diff[idx0 + 1]
            crossovers.append(x1 - y1 * (x2 - x1) / (y2 - y1))

    SNR_ind_avg    = np.mean(SNR_ind_all,   axis=0)
    SNR_op_avg     = np.mean(SNR_op_all,    axis=0)
    SNR_ind_median = np.median(SNR_ind_all, axis=0)
    SNR_op_median  = np.median(SNR_op_all,  axis=0)
    SNR_ind_min    = np.min(SNR_ind_all,    axis=0)
    SNR_op_min     = np.min(SNR_op_all,     axis=0)

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(B_sweep, SNR_ind_avg,    lw=2.5, color='steelblue',  linestyle='-',  label="Inductive mean")
    ax.plot(B_sweep, SNR_op_avg,     lw=2.5, color='darkorange', linestyle='-',  label="Optical mean")
    ax.plot(B_sweep, SNR_ind_median, lw=2.0, color='steelblue',  linestyle='--', label="Inductive median")
    ax.plot(B_sweep, SNR_op_median,  lw=2.0, color='darkorange', linestyle='--', label="Optical median")
    ax.plot(B_sweep, SNR_ind_min,    lw=2.0, color='steelblue',  linestyle=':',  label="Inductive minimum")
    ax.plot(B_sweep, SNR_op_min,     lw=2.0, color='darkorange', linestyle=':',  label="Optical minimum")

    # --- Crossover markers ---
    if len(crossovers) > 0:
        B_geom   = np.exp(np.mean(np.log(crossovers)))
        B_med    = np.median(crossovers)
        B_min    = np.min(crossovers)
        n_no_cross = len(param.d_o) - len(crossovers)

        for B_c, snr_curve, colour, marker, lbl in [
            (B_geom, SNR_ind_avg,    'black',       '*', f"Geom. mean crossing: {B_geom:.3f} T"),
            (B_med,  SNR_ind_median, 'crimson',     'D', f"Median crossing: {B_med:.3f} T"),
            (B_min,  SNR_ind_min,    'forestgreen', '^', f"Minimum crossing: {B_min:.3f} T"),
        ]:
            SNR_c = np.interp(B_c, B_sweep, snr_curve)
            ax.scatter(B_c, SNR_c, s=90, zorder=6, color=colour, marker=marker, label=lbl)
            smart_annotate.smart_annotate(ax, B_c, SNR_c, f"{B_c:.3f} T", color=colour, fontsize=10)

        if n_no_cross > 0:
            ax.text(0.98, 0.98,
                    f"{n_no_cross}/{len(param.d_o)} capillaries: no crossing",
                    transform=ax.transAxes, fontsize=10, color='#444444',
                    ha='right', va='top',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=2))


    ax.set_title(rf"Average", fontsize=14)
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
        save_dir = os.path.join(script_dir, "..", "..", "Plots", "averages")
        os.makedirs(save_dir, exist_ok=True)
        filepath = os.path.join(save_dir, "avg_SNR_vs_B.pdf")
        plt.savefig(filepath, format='pdf', dpi=300)
        print(f"Saved plot to {filepath}")

    if show:
        plt.show()
    else:
        plt.close(fig)

        

def plot_avg_vs_N(save, show):
    B0      = 1.0
    N_sweep = np.logspace(15, 23, 500)

    SNR_ind_all, SNR_op_all = [], []
    crossovers_N = []

    for i in range(len(param.d_o)):
        vol     = param.volume[i]
        V_n     = ind.get_noise(param.R_RF[i])
        B_noise = op.get_noise(param.sensitivity)

        S_ind = ind.SNR_Inductive(ind.get_signal(param.n_density[i], N_sweep, B0), V_n)
        S_op  = op.SNR_Optical(op.get_signal(N_sweep, vol, B0, param.eta), B_noise)

        SNR_ind_all.append(S_ind)
        SNR_op_all.append(S_op)

        diff = S_ind - S_op
        sc   = np.where(np.diff(np.sign(diff)) != 0)[0]
        if len(sc) > 0:
            idx0   = sc[0]
            n1, n2 = N_sweep[idx0], N_sweep[idx0 + 1]
            d1, d2 = diff[idx0], diff[idx0 + 1]
            crossovers_N.append(n1 - d1 * (n2 - n1) / (d2 - d1))

    SNR_ind_mean   = np.mean(SNR_ind_all,   axis=0)
    SNR_op_mean    = np.mean(SNR_op_all,    axis=0)
    SNR_ind_median = np.median(SNR_ind_all, axis=0)
    SNR_op_median  = np.median(SNR_op_all,  axis=0)
    SNR_ind_min    = np.min(SNR_ind_all,    axis=0)
    SNR_op_min     = np.min(SNR_op_all,     axis=0)

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(N_sweep, SNR_op_mean,    lw=2.5, color='steelblue',   linestyle='-',  label="Optical mean")
    ax.plot(N_sweep, SNR_ind_mean,   lw=2.5, color='steelblue',   linestyle='--', label="Inductive mean")
    ax.plot(N_sweep, SNR_op_median,  lw=2.5, color='darkorange',  linestyle='-',  label="Optical median")
    ax.plot(N_sweep, SNR_ind_median, lw=2.5, color='darkorange',  linestyle='--', label="Inductive median")
    ax.plot(N_sweep, SNR_op_min,     lw=2.5, color='forestgreen', linestyle='-',  label="Optical minimum")
    ax.plot(N_sweep, SNR_ind_min,    lw=2.5, color='forestgreen', linestyle='--', label="Inductive minimum")

    # Crossover markers
    if len(crossovers_N) > 0:
        N_mean_cross = np.exp(np.mean(np.log(crossovers_N)))
        N_med_cross  = np.median(crossovers_N)
        N_min_cross  = np.min(crossovers_N)

        for N_c, snr_curve, mk, clr, lbl in [
            (N_mean_cross, SNR_ind_mean,   '*', 'steelblue',   f"Mean crossing: {N_mean_cross:.1e}"),
            (N_med_cross,  SNR_ind_median, 'D', 'darkorange',  f"Median crossing: {N_med_cross:.1e}"),
            (N_min_cross,  SNR_ind_min,    '^', 'forestgreen', f"Minimum crossing: {N_min_cross:.1e}"),
        ]:
            SNR_c = np.interp(N_c, N_sweep, snr_curve)
            ax.scatter(N_c, SNR_c, s=90, zorder=6, color=clr, marker=mk, label=lbl)
            smart_annotate.smart_annotate(ax, N_c, SNR_c, f"{N_c:.1e}", color=clr, fontsize=10)

    # SNR_ind/SNR_opt ratio annotations (bottom-right, one per aggregate)
    ratio_lines = [
        (np.median(SNR_ind_mean   / SNR_op_mean),   'steelblue',   'Mean'),
        (np.median(SNR_ind_median / SNR_op_median), 'darkorange',  'Median'),
        (np.median(SNR_ind_min    / SNR_op_min),    'forestgreen', 'Minimum'),
    ]
    for k, (ratio, colour, label) in enumerate(reversed(ratio_lines)):
        ax.annotate(f"{label}:  $SNR_{{ind}}/SNR_{{opt}}$ = {ratio:.2f}",
                    xy=(0.95, 0.04 + k * 0.06), xycoords='axes fraction',
                    fontsize=10, color=colour, ha='right', va='bottom',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.6, pad=1))

    ax.set_title(r"Average", fontsize=14)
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
        save_dir = os.path.join(script_dir, "..", "..", "Plots", "averages")
        os.makedirs(save_dir, exist_ok=True)
        filepath = os.path.join(save_dir, "avg_SNR_vs_N.pdf")
        plt.savefig(filepath, format='pdf', dpi=300)
        print(f"Saved plot to {filepath}")

    if show:
        plt.show()
    else:
        plt.close(fig)