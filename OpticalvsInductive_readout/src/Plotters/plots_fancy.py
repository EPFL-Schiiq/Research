import os
import numpy as np
import matplotlib.pyplot as plt
from modules import parameters as param
from modules import inductive as ind
from modules import optical as op
from Plotters import smart_annotate


def plot_sensitivity_vs_B(save, show):
    
    B_sweep = np.linspace(0.01, 3.0, 500)
    N_nuclei = 6.7e28
    
    sensitivities = [param.bad_sensitivity, param.sensitivity, param.good_sensitivity, param.best_sensitivity, param.lim_sensitivity]
    colours = ['red', 'orange', 'green', 'blue', 'purple']
    sensitivity_labels = ['80', '7', '1', '0.5', '0.01']  # Labels for legend
    
    for i in range(len(param.d_o)):
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        
        vol = param.volume[i]
        N_tot = N_nuclei * vol
        
        V_n = ind.get_noise(param.R_RF[i])
        signal = ind.get_signal(param.n_density[i], N_tot, B_sweep)
        SNR_ind = ind.SNR_Inductive(signal, V_n)
        
        for sensitivity, colour, label in zip(sensitivities, colours, sensitivity_labels):
            B_noise = op.get_noise(sensitivity)
            B_sig = op.get_signal(N_tot, vol, B_sweep, param.eta)
            SNR_op = op.SNR_Optical(B_sig, B_noise)
            ax.plot(B_sweep, SNR_op, label=f"{label}", color=colour)
            
            # Find crossover point
            diff = SNR_ind - SNR_op
            sign_change = np.where(np.diff(np.sign(diff)))[0]
            
            if len(sign_change) > 0:
                idx0 = sign_change[0]
                x1, x2 = B_sweep[idx0], B_sweep[idx0 + 1]
                y1, y2 = diff[idx0], diff[idx0 + 1]
                B_cross = x1 - y1 * (x2 - x1) / (y2 - y1)
                
                S1, S2 = SNR_ind[idx0], SNR_ind[idx0 + 1]
                S_cross = S1 + (B_cross - x1) * (S2 - S1) / (x2 - x1)
                
                ax.scatter(B_cross, S_cross, color=colour, s=45, zorder=5)
                smart_annotate.smart_annotate(ax, B_cross, S_cross, f"{B_cross:.3f} T", color=colour)
        
        ax.plot(B_sweep, SNR_ind, label="Inductive", color='black', linewidth=2)
        
        # Title and labels for B-Field plot
        ax.set_title(rf"Capillary {param.d_o[i]} mm, sensitivity in fT/$\sqrt{{Hz}}$", fontsize=14)
        ax.set_xlabel(r"$B_0$ [T]", fontsize=14)  # Fixed: B-field label, NOT "Total Spins"
        ax.set_ylabel("SNR", fontsize=14)
        ax.set_yscale('log')  # Log scale for y-axis only (B-sweep is linear)
        
        # Grid settings
        ax.grid(True, which='major', linestyle='--', alpha=0.7)
        
        # Legend
        ax.legend(fontsize=11, loc='best')
        
        # Tick formatting
        ax.tick_params(axis='both', which='major', direction='in', labelsize=12, width=1.5, length=6)
        ax.tick_params(axis='both', which='minor', direction='in', labelsize=10, width=1, length=4)
        
        plt.tight_layout()
        
        if save:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            save_dir = os.path.join(script_dir, "..", "..", "Plots", "fancy", "sensitivity", "f_B")
            os.makedirs(save_dir, exist_ok=True)
            filename = f"Capillary_{i}_{param.d_o[i]:.1f}mm_f_B.pdf"
            filepath = os.path.join(save_dir, filename)
            plt.savefig(filepath, format='pdf', dpi=300)
            print(f"Saved plot to {filepath}")

        if show:
            plt.show()
        else:
            plt.close(fig)



def plot_sensitivity_vs_N(save, show):
    B0=1
    N_sweep = np.logspace(15, 22, 500)
    N_nuclei = 6.7e28
    
    sensitivities = [param.bad_sensitivity, param.sensitivity, param.good_sensitivity, param.best_sensitivity, param.lim_sensitivity]
    colours = ['red', 'orange', 'green', 'blue', 'purple']
    ratio_lines = []

    
    for i in range(len(param.d_o)):
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        
        vol = param.volume[i]
        
        V_n = ind.get_noise(param.R_RF[i])
        signal = ind.get_signal(param.n_density[i], N_sweep, B0)
        SNR_ind = ind.SNR_Inductive(signal, V_n)
        
        for sensitivity, colour in zip(sensitivities, colours):
            B_noise = op.get_noise(sensitivity)
            B_sig = op.get_signal(N_sweep, vol, B0, param.eta)
            SNR_op = op.SNR_Optical(B_sig, B_noise)
            ax.plot(N_sweep, SNR_op, label=f"{sensitivity * 1e15:g}", color=colour)



        ratio_lines = []
        for sensitivity, colour in zip(sensitivities, colours):
            B_noise = op.get_noise(sensitivity)
            B_sig = op.get_signal(N_sweep, vol, B0, param.eta)
            SNR_op = op.SNR_Optical(B_sig, B_noise)
            ratio = np.median(SNR_ind / SNR_op)
            ratio_lines.append((f"$SNR_{{ind}}/SNR_{{opt}}$ = {ratio:.2f}", colour))

        for k, (text, colour) in enumerate(reversed(ratio_lines)):
            ax.annotate(text, xy=(0.95, 0.04 + k * 0.06), xycoords='axes fraction',
                        fontsize=10, color=colour, ha='right', va='bottom', bbox=dict(facecolor='white', edgecolor='none', alpha=0.6, pad=1))

        
        ax.plot(N_sweep, SNR_ind, label="Inductive", color='black', linewidth=2)
        
        ax.set_title(rf"Capillary {param.d_o[i]} mm, sensitivity in fT/$\sqrt{{Hz}}$", fontsize=14)
        ax.set_xlabel("Total Number of Spins ($N_{total}$)", fontsize=12)
        ax.set_ylabel("SNR", fontsize=12)
        ax.set_xscale('log')
        ax.set_yscale('log')
        
        # Grid for log axes (major and minor)
        ax.grid(True, which='major', linestyle='--', alpha=0.7, linewidth=0.8)
        
        ax.legend(fontsize=11, loc='best')
        
        # Tick formatting (inside the plot)
        ax.tick_params(axis='both', which='major', direction='in', labelsize=12, width=1.5, length=6)
        ax.tick_params(axis='both', which='minor', direction='in', labelsize=10, width=1, length=4)
        
        plt.tight_layout()
        
        if save:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            save_dir = os.path.join(script_dir, "..", "..", "Plots", "fancy", "sensitivity", "f_N")
            os.makedirs(save_dir, exist_ok=True)
            filename = f"Capillary_{i}_{param.d_o[i]:.1f}mm_f_N.pdf"
            filepath = os.path.join(save_dir, filename)
            plt.savefig(filepath, format='pdf', dpi=300)
            print(f"Saved plot to {filepath}")

        if show:
            plt.show()
        else:
            plt.close(fig)




def plot_eta_vs_B(save, show):
    B_sweep = np.linspace(0.01, 3.0, 500)
    N_nuclei = 6.7e28

    eta_list = [param.eta_remote_far, param.eta_remote, param.eta_realisitc, param.eta, param.eta_ideal]
    colours = ['red', 'orange', 'green', 'blue', 'purple']

    for i in range(len(param.d_o)):
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))

        vol = param.volume[i]
        N_tot = N_nuclei * vol
        V_n = ind.get_noise(param.R_RF[i])
        B_noise = op.get_noise(param.sensitivity)

        signal = ind.get_signal(param.n_density[i], N_tot, B_sweep)
        SNR_ind = ind.SNR_Inductive(signal, V_n)

        for eta, colour in zip(eta_list, colours):
            B_sig = op.get_signal(N_tot, vol, B_sweep, eta=eta)
            SNR_op = op.SNR_Optical(B_sig, B_noise)
            ax.plot(B_sweep, SNR_op, lw=2, color=colour, label=rf"$\eta={eta}$")

            diff = SNR_ind - SNR_op
            sign_change = np.where(np.diff(np.sign(diff)))[0]
            if len(sign_change) > 0:
                idx0 = sign_change[0]
                x1, x2 = B_sweep[idx0], B_sweep[idx0 + 1]
                y1, y2 = diff[idx0], diff[idx0 + 1]
                B_cross = x1 - y1 * (x2 - x1) / (y2 - y1)
                S1, S2 = SNR_ind[idx0], SNR_ind[idx0 + 1]
                S_cross = S1 + (B_cross - x1) * (S2 - S1) / (x2 - x1)
                ax.scatter(B_cross, S_cross, color=colour, s=45, zorder=5)
                smart_annotate.smart_annotate(ax, B_cross, S_cross, f"{B_cross:.3f} T", color=colour)

        ax.plot(B_sweep, SNR_ind, color='black', lw=2.5, label="Inductive")

        ax.set_title(f"Capillary {param.d_o[i]} mm", fontsize=14)
        ax.set_xlabel(r"$B_0$ [T]", fontsize=14)
        ax.set_ylabel("SNR", fontsize=14)
        ax.set_yscale('log')
        ax.grid(True, which='major', linestyle='--', alpha=0.7)
        ax.legend(fontsize=11, loc='best')
        ax.tick_params(axis='both', which='major', direction='in', labelsize=12, width=1.5, length=6)
        ax.tick_params(axis='both', which='minor', direction='in', labelsize=10, width=1, length=4)

        plt.tight_layout()

        if save:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            save_dir = os.path.join(script_dir, "..", "..", "Plots", "fancy", "eta", "eta_B")
            os.makedirs(save_dir, exist_ok=True)
            filename = f"Capillary_{i}_{param.d_o[i]:.1f}mm_eta_B.pdf"
            filepath = os.path.join(save_dir, filename)
            plt.savefig(filepath, format='pdf', dpi=300)
            print(f"Saved plot to {filepath}")

        if show:
            plt.show()
        else:
            plt.close(fig)
            


def plot_eta_vs_N(save, show):
    B0 = 1
    N_sweep = np.logspace(15, 22, 500)

    eta_list = [param.eta_remote_far, param.eta_remote, param.eta_realisitc, param.eta, param.eta_ideal]
    colours = ['red', 'orange', 'green', 'blue', 'purple']

    for i in range(len(param.d_o)):
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))

        vol = param.volume[i]
        V_n = ind.get_noise(param.R_RF[i])
        B_noise = op.get_noise(param.sensitivity)

        signal = ind.get_signal(param.n_density[i], N_sweep, B0)
        SNR_ind = ind.SNR_Inductive(signal, V_n)

        for eta, colour in zip(eta_list, colours):
            B_sig = op.get_signal(N_sweep, vol, B0, eta=eta)
            SNR_op = op.SNR_Optical(B_sig, B_noise)
            ax.plot(N_sweep, SNR_op, lw=2, color=colour, label=rf"$\eta={eta}$")

        # Ratio annotations (bottom-right, stacked)
        ratio_lines = []
        for eta, colour in zip(eta_list, colours):
            B_sig = op.get_signal(N_sweep, vol, B0, eta=eta)
            SNR_op = op.SNR_Optical(B_sig, B_noise)
            ratio = np.median(SNR_ind / SNR_op)
            ratio_lines.append((f"$SNR_{{ind}}/SNR_{{opt}}$ = {ratio:.2f}", colour))

        for k, (text, colour) in enumerate(reversed(ratio_lines)):
            ax.annotate(text, xy=(0.95, 0.04 + k * 0.06), xycoords='axes fraction',
                        fontsize=10, color=colour, ha='right', va='bottom',
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.6, pad=1))

        ax.plot(N_sweep, SNR_ind, color='black', lw=2.5, label="Inductive")

        ax.set_title(f"Capillary {param.d_o[i]} mm", fontsize=14)
        ax.set_xlabel(r"Total Number of Spins ($N_{total}$)", fontsize=14)
        ax.set_ylabel("SNR", fontsize=14)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.grid(True, which='major', linestyle='--', alpha=0.7)
        ax.legend(fontsize=11, loc='best')
        ax.tick_params(axis='both', which='major', direction='in', labelsize=12, width=1.5, length=6)
        ax.tick_params(axis='both', which='minor', direction='in', labelsize=10, width=1, length=4)

        plt.tight_layout()

        if save:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            save_dir = os.path.join(script_dir, "..", "..", "Plots", "fancy", "eta", "eta_N")
            os.makedirs(save_dir, exist_ok=True)
            filename = f"Capillary_{i}_{param.d_o[i]:.1f}mm_eta_N.pdf"
            filepath = os.path.join(save_dir, filename)
            plt.savefig(filepath, format='pdf', dpi=300)
            print(f"Saved plot to {filepath}")

        if show:
            plt.show()
        else:
            plt.close(fig)