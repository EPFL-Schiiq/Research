import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from modules import parameters as param
from modules import inductive as ind
from modules import optical as op
from Plotters import smart_annotate

def _plot_and_annotate(ax, x_data, S_ind, S_opt, title, xlabel, is_log_x=False, unit="", xlabel_unit=""):
    ax.plot(x_data, S_ind, label="Inductive", linewidth=2)
    ax.plot(x_data, S_opt, label="Optical", linewidth=2)

    diff = S_ind - S_opt
    sign_change = np.where(np.diff(np.sign(diff)))[0]

    if len(sign_change) > 0:
        idx = sign_change[0]
        f_diff = interp1d(x_data, diff, kind='linear')
        x_cross = brentq(f_diff, x_data[idx], x_data[idx+1])
        f_S_ind = interp1d(x_data, S_ind, kind='linear')
        S_cross = f_S_ind(x_cross)
        ax.scatter(x_cross, S_cross, zorder=5, s=50, color='black')
        smart_annotate.smart_annotate(ax, x_cross, S_cross, f"{x_cross:.3f} T", color="black")


    # Title and labels
    ax.set_title(title, fontsize=14)
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel("SNR", fontsize=14)

    # Tick parameters: inward direction, larger size
    ax.tick_params(axis='both', which='major', direction='in', labelsize=12, width=1.5, length=6)
    ax.tick_params(axis='both', which='minor', direction='in', labelsize=10, width=1, length=4)

    # Scales and grid
    ax.set_yscale('log')
    if is_log_x:
        ax.set_xscale('log')
        ax.grid(True, which='major', linestyle='--', linewidth=0.5)
        ax.minorticks_off()
    else:
        ax.grid(True, which='major', linestyle='--', linewidth=0.5)

    ax.legend(fontsize=12, loc='best')


def plot_SNR_vs_B(i=0, save=True, show=False):
    N_nuclei = 6.7e28
    V_s = param.volume[i]
    V_n = ind.get_noise(param.R_RF[i])
    B_noise = op.get_noise(param.sensitivity)
    N_tot_fixed = N_nuclei * V_s

    B_sweep = np.linspace(0.01, 3.0, 500)
    S_ind_B = ind.SNR_Inductive(ind.get_signal(param.n_density[i], N_tot_fixed, B_sweep), V_n)
    S_opt_B = op.SNR_Optical(op.get_signal(N_tot_fixed, V_s, B_sweep, param.eta), B_noise)

    fig, ax = plt.subplots(figsize=(7, 5))
    _plot_and_annotate(ax, B_sweep, S_ind_B, S_opt_B, title=f"Capillary {param.d_o[i]} mm", xlabel="Magnetic Field $B_0$ [T]", unit=" T")

    plt.tight_layout()
    if save:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        save_dir = os.path.join(script_dir, "..", "..", "Plots", "base", "Bsweep")
        os.makedirs(save_dir, exist_ok=True)
        filename = f"Capillary_{i}_{param.d_o[i]:.1f}mm.pdf"
        filepath = os.path.join(save_dir, filename)
        plt.savefig(filepath, format='pdf', dpi=300)
        print(f"Saved plot to {filepath}")

    if show:
        plt.show()
    else:
        plt.close(fig)




def plot_SNR_vs_N(i=0, save=False, show=True, B_fixed=1.0):
    N_nuclei = 6.7e28
    V_s = param.volume[i]
    V_n = ind.get_noise(param.R_RF[i])
    B_noise = op.get_noise(param.sensitivity)

    N_sweep = np.logspace(15, 23, 500)
    S_ind = ind.SNR_Inductive(ind.get_signal(param.n_density[i], N_sweep, B_fixed), V_n)
    S_opt = op.SNR_Optical(op.get_signal(N_sweep, V_s, B_fixed, param.eta), B_noise)

    # Compute constant ratio
    ratio = np.median(S_ind / S_opt)
    ratio_text = f"$\\frac{{SNR_{{ind}}}}{{SNR_{{opt}}}} = {ratio:.2f}$"

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(N_sweep, S_ind, label="Inductive", linewidth=2)
    ax.plot(N_sweep, S_opt, label="Optical", linewidth=2)

    # Place annotation in top-left corner with a small offset from the axes
    ax.annotate(ratio_text, xy=(0.75, 0.25), xycoords='axes fraction',
                fontsize=15, color='black', ha='left', va='top',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=2))

    # Formatting (same as before)
    ax.set_title(f"Capillary {param.d_o[i]} mm", fontsize=14)
    ax.set_xlabel("Total Spins $N_{total}$", fontsize=14)
    ax.set_ylabel("SNR", fontsize=14)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.tick_params(axis='both', which='major', direction='in', labelsize=12, width=1.5, length=6)
    ax.tick_params(axis='both', which='minor', direction='in', labelsize=10, width=1, length=4)
    ax.grid(True, which='major', linestyle='--', linewidth=0.5)
    ax.legend(fontsize=12, loc='best')   # unchanged, keeps automatic placement
    plt.tight_layout()
    if save:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        save_dir = os.path.join(script_dir, "..", "..", "Plots", "base", "Nsweep")
        os.makedirs(save_dir, exist_ok=True)
        filename = f"Capillary_{i}_{param.d_o[i]:.1f}mm.pdf"
        filepath = os.path.join(save_dir, filename)
        plt.savefig(filepath, format='pdf', dpi=300)
        print(f"Saved plot to {filepath}")

    if show:
        plt.show()
    else:
        plt.close(fig)





def plot_SNR_3D(save, show):

    sensitivity = param.sensitivity

    B_vals = np.linspace(0.01, 3.0, 500)
    N_vals = np.logspace(15, 23, 500)
    B_grid, N_grid = np.meshgrid(B_vals, N_vals)

    # --- Font size settings (adjust as needed) ---
    label_fs = 14      # axis label font size
    tick_fs  = 12      # tick label font size
    ann_fs   = 12      # annotation font size ("Optical better" etc.)

    for i in range(len(param.d_o)):
        fig = plt.figure(figsize=(14, 6))

        # --- left: 3D wireframe plot ---
        ax3d = fig.add_subplot(121, projection='3d')

        V_s = param.volume[i]
        V_n = ind.get_noise(param.R_RF[i])
        B_noise = op.get_noise(sensitivity)

        S_ind = ind.SNR_Inductive(ind.get_signal(param.n_density[i], N_grid, B_grid), V_n)
        S_opt = op.SNR_Optical(op.get_signal(N_grid, V_s, B_grid, param.eta), B_noise)

        S_ind = np.maximum(S_ind, 1e-30)
        S_opt = np.maximum(S_opt, 1e-30)

        X = B_grid
        Y = np.log10(N_grid)
        Z1 = np.log10(S_ind)
        Z2 = np.log10(S_opt)

        ax3d.plot_wireframe(X, Y, Z1, color='blue', linewidth=0.7, label='Inductive')
        ax3d.plot_wireframe(X, Y, Z2, color='red', linewidth=0.7, label='Optical')

        # Find crossover points for 3D curve
        cross_B, cross_N, cross_Z = [], [], []
        for row in range(len(N_vals)):
            diff = S_ind[row, :] - S_opt[row, :]
            sign_change = np.where(diff[:-1] * diff[1:] < 0)[0]
            if len(sign_change) > 0:
                j = sign_change[0]
                b1, b2 = B_vals[j], B_vals[j+1]
                d1, d2 = diff[j], diff[j+1]
                B_cross = b1 - d1 * (b2 - b1) / (d2 - d1)
                s1 = S_ind[row, j]
                s2 = S_ind[row, j+1]
                S_cross = s1 + (B_cross - b1)*(s2 - s1)/(b2 - b1)
                cross_B.append(B_cross)
                cross_N.append(np.log10(N_vals[row]))
                cross_Z.append(np.log10(S_cross))

        if len(cross_B) > 0:
            ax3d.plot(cross_B, cross_N, cross_Z, color='green', linewidth=3, label='Crossover')
            ax3d.scatter(cross_B, cross_N, cross_Z, color='black', s=18)

        ax3d.set_title(f"Capillary {param.d_o[i]} mm", fontsize=14)
        ax3d.set_xlabel("B₀ [T]", fontsize=label_fs)           # CHANGED
        ax3d.set_ylabel("log₁₀(N)", fontsize=label_fs)          # CHANGED
        ax3d.set_zlabel("log₁₀(SNR)", fontsize=label_fs)        # CHANGED
        ax3d.tick_params(axis='both', labelsize=tick_fs)        # CHANGED (applies to x,y,z)
        ax3d.view_init(elev=25, azim=-55)
        ax3d.legend(fontsize=11)

        # --- right: 2D contour map ---
        ax2d = fig.add_subplot(122)

        # Compute log ratio for colormap
        Z_ratio = np.log10(S_ind / S_opt)

        cf = ax2d.contourf(B_grid, Y, Z_ratio, levels=30, cmap='RdBu',
                           vmin=-np.max(np.abs(Z_ratio)), vmax=np.max(np.abs(Z_ratio)))
        ax2d.contour(B_grid, Y, Z_ratio, levels=[0], colors='black', linewidths=2.5)

        if len(cross_B) > 0:
            # choose fewer labels so it doesn't get crowded
            for b in cross_B[::10]:
                ax2d.text(b, 14.7, f"{b:.3f}", color='black', fontsize=tick_fs,  # CHANGED
                          ha='center', va='top', rotation=45)

        # Label the two regions (font size increased)
        ax2d.text(0.3, 21, 'Optical\nbetter', color='black', fontsize=ann_fs,    # CHANGED
                  ha='center', va='center')
        ax2d.text(2.5, 16, 'Inductive\nbetter', color='black', fontsize=ann_fs,  # CHANGED
                  ha='center', va='center')

        # Colorbar with increased tick label size and label size
        cbar = fig.colorbar(cf, ax=ax2d, label=r'$\log_{10}({\rm SNR_{ind}/SNR_{opt}})$')
        cbar.ax.tick_params(labelsize=tick_fs)                                   # CHANGED
        cbar.set_label(label=r'$\log_{10}({\rm SNR_{ind}/SNR_{opt}})$', fontsize=label_fs)  # CHANGED

        ax2d.set_title(f"Capillary {param.d_o[i]} mm — Crossover map")
        ax2d.set_xlabel("B₀ [T]", fontsize=label_fs)                             # CHANGED
        ax2d.set_ylabel(r"$\log_{10}(N)$", fontsize=label_fs)                    # CHANGED
        ax2d.tick_params(axis='both', labelsize=tick_fs)                         # CHANGED
        plt.subplots_adjust(bottom=0.15)
        plt.tight_layout()

        if save:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            save_dir = os.path.join(script_dir, "..", "..", "Plots", "base", "3D")
            os.makedirs(save_dir, exist_ok=True)
            filename = f"Capillary_{i}_{param.d_o[i]:.1f}mm.pdf"
            filepath = os.path.join(save_dir, filename)
            plt.savefig(filepath, format='pdf', dpi=300)
            print(f"Saved plot to {filepath}")

        if show:
            plt.show()
        else:
            plt.close(fig)