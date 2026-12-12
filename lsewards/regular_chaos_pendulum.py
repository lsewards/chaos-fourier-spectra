import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from numpy.fft import rfft, rfftfreq
import control as ct


def eqn(t, variables, q,f,omega):
    """
    The Equation of motion for a force damped pendulum.
    """
    [theta, theta_dot] = variables

    theta_ddot = (f * np.cos(omega*t)) - (q * theta_dot) - np.sin(theta)

    return [theta_dot, theta_ddot]


def run_simulation( theta_0, theta_dot_0, F, omega, q, t_end, dt):
    """
    Run a simulation of the damped pendulum.

    Return: theta, theta_dot, t
    """
    if t_end <= 0:
        raise ValueError("t_end must be positive")
    if dt <= 0:
        raise ValueError("dt must be positive")

    params = (q, F, omega)
    y0 = [theta_0, theta_dot_0]

    num_samples = int(round(t_end / dt)) + 1
    t = np.linspace(0, t_end, num_samples)

    sol = solve_ivp(eqn, (0, t_end), y0, t_eval=t, args=params)

    if not sol.success:
        raise RuntimeError(f"Pendulum simulation failed: {sol.message}")
    return sol.y[0], sol.y[1], sol.t


def plot_coordinates_time_series(sol1, label1 = "label1", sol2 = None, label2 = "label2"):

    theta1, theta_dot1, t1 = sol1
    if sol2 is not None:
        theta2, theta_dot2, t2 = sol2

    # Coordinates over time plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)

    ax1.plot( t1, theta1, color='green', label=label1)
    if sol2 is not None:
        ax1.plot( t2, theta2, color='blue', label=label2)
        ax1.legend()
    ax1.set_ylabel(r'Angular Displacement, $\theta$')
    ax1.grid()


    ax2.plot(t1, theta_dot1, color='orange', label=label1)
    if sol2 is not None:
        ax2.plot(t2, theta_dot2, color='purple', label=label2)
        ax2.legend()
    ax2.set_ylabel(r'Angular Velocity, $\dot{\theta}$')
    ax2.grid()

    plt.xlabel('Time')
    plt.tight_layout()
    plt.savefig('coordinates_time_series.png', dpi=300)
    plt.show()


def plot_phase_space(sol1, F1, label1 = "label1", sol2=None, F2=None, label2=None, phase_plane_plot=False):
    def _generate_phase_plane_plot(F):
        '''
        EXPERIMENTAL: Generate a phase plane plot using the control library's phase_plane_plot function.
        '''
        def sys_update(t, x, u, params):
            q, f, omega = params['q'], params['F'], params['omega']
            ddtheta = (f * np.cos(omega * t)) - (q * x[1]) - np.sin(x[0])
            return np.array([x[1], ddtheta])

        params = {'q': 1 / 2, 'F': F, 'omega': 2 / 3}  # q, f, omega
        sys = ct.nlsys(sys_update, states=2, inputs=0, outputs=2)

        axis_limits = [-3, 3, -3, 3]
        ct.phase_plane_plot(sys, axis_limits, params=params, title='',
                            plot_streamlines=False, plot_vectorfield=True,
                            plot_equilpoints=True, plot_separatrices=False)
        plt.xlabel(r'Angular displacement, $\theta$')
        plt.ylabel(r'Angular velocity, $\dot{\theta}$')
        plt.show()

    theta1, theta_dot1, t1 = sol1
    if sol2 is not None:
        theta2, theta_dot2, t2 = sol2

    if phase_plane_plot:
        _generate_phase_plane_plot(F1)
        if sol2 is not None and F2 is not None:
            _generate_phase_plane_plot(F2)

    # Coordinates in phase space
    plt.figure(figsize=(7, 5))
    plt.scatter(theta1[0], theta_dot1[0], color='green', s=100, label='Start')
    plt.scatter(theta1[-1], theta_dot1[-1], color='red', s=100, label='End')
    plt.plot(theta1, theta_dot1, color='orange', label=label1)
    if sol2 is not None:
        plt.scatter(theta2[0], theta_dot2[0], color='green', s=100)
        plt.scatter(theta2[-1], theta_dot2[-1], color='red', s=100)
        plt.plot(theta2, theta_dot2, color='blue', label=label2)
    plt.ylabel('Angular Velocity')
    plt.xlabel('Angular Displacement')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig('phase_space.png', dpi=300)
    plt.show()


def plot_power_spectrum(sol1, fs1, label1 = "label1", sol2 = None, label2 = "label2", fs2 = None):

    theta, theta_dot, t = sol1

    # Compute the real FFT magnitudes of theta and theta_dot
    fft_theta = abs(rfft(theta - np.mean(theta)))  # Subtract mean to remove DC component
    fft_theta_dot = abs(rfft(theta_dot - np.mean(theta_dot)))  # Subtract mean to remove DC component

    # Compute the corresponding frequencies
    freq = rfftfreq(len(theta_dot), 1/fs1)

    # Find the peak frequency in the FFT of theta_dot
    print(f"Peak frequency for {label1}")
    print(f"theta FFT: {freq[np.argmax(fft_theta)]}")
    print(f"theta_dot FFT: {freq[np.argmax(fft_theta_dot)]}")

    # Repeates the same for the second solution if provided
    if sol2 is not None:
        theta2, theta_dot2, t2 = sol2

        fft_theta2 = abs(rfft(theta2 - np.mean(theta2)))  # Subtract mean to remove DC component
        fft_theta_dot2 = abs(rfft(theta_dot2 - np.mean(theta_dot2)))  # Subtract mean to remove DC component

        freq2 = rfftfreq(len(theta_dot2), 1 / fs2)
        print(f"Peak frequency for {label2}")
        print(f"theta FFT: {freq2[np.argmax(fft_theta2)]}")
        print(f"theta_dot FFT: {freq2[np.argmax(fft_theta_dot2)]}")

    # Spectral frequencies of coordinates (FFT)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)

    # theta spectrum
    ax1.plot(freq, fft_theta, color='green')
    if sol2 is not None:
        ax1.plot(freq2, fft_theta2, color='blue')
        ax1.legend([label1, label2])
    ax1.set_ylabel(r'FFT of $\theta (t)$')
    ax1.set_yscale('log')
    ax1.grid()

    # theta_dot spectrum
    ax2.plot(freq, fft_theta_dot, color='orange')
    if sol2 is not None:
        ax2.plot(freq2, fft_theta_dot2, color='purple')
        ax2.legend([label1, label2])
    ax2.set_ylabel(r'FFT of $\dot{\theta} (t)$')
    ax2.set_yscale('log')
    ax2.grid()

    plt.xlim(0, 1)
    plt.xlabel('Frequency')
    plt.tight_layout()
    plt.savefig('power_spectrum.png', dpi=300)
    plt.show()


def run_case(F, theta_0, theta_dot_0, burn_in = False, view_plot = False):
    # constants
    q = 1/2 # Damping coefficient
    omega = 2 / 3 # Driving frequency

    dt = 1e-3
    t_end = 200

    fs = 1 / dt  # Sampling frequency

    theta, theta_dot, t = run_simulation(theta_0, theta_dot_0, F, omega, q, t_end=t_end, dt=dt)

    # discard initial instabilities (burn-in)
    if burn_in:
        burn_in_steps = int(len(theta) * 0.205)

        theta = theta[burn_in_steps:]
        theta_dot = theta_dot[burn_in_steps:]
        t = t[burn_in_steps:]

    # Repack the solution into a single variable for plotting
    sol = [theta, theta_dot, t]

    if view_plot:
        plot_coordinates_time_series(sol)
        plot_phase_space(sol, F, phase_plane_plot=False)
        plot_power_spectrum(sol, fs)
    return sol, fs


def perturbation_analysis(F_chaotic, F_regular, theta_0, theta_dot_0, perturbation=0.0001, burn_in=True):

    # perturbed cases
    petheta_0 = theta_0 + perturbation

    sol_pert_reg, _ =  run_case(F_regular, petheta_0, theta_dot_0, burn_in=burn_in)
    sol_pert_chao, _ = run_case(F_chaotic, petheta_0, theta_dot_0, burn_in=burn_in)

    # unperturbed cases
    sol_reg, _ = run_case(F_regular, theta_0, theta_dot_0, burn_in=burn_in)
    sol_chao, _ = run_case(F_chaotic, theta_0, theta_dot_0, burn_in=burn_in)

    # Compute the differences between perturbed and unperturbed solutions for both cases
    diff_theta_reg = np.abs(sol_reg[0] - sol_pert_reg[0])
    diff_dtheta_reg = np.abs(sol_reg[1] - sol_pert_reg[1])

    diff_theta_chao = np.abs(sol_chao[0] - sol_pert_chao[0])
    diff_dtheta_chao = np.abs(sol_chao[1] - sol_pert_chao[1])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)

    # regular difference
    ax1.plot( sol_reg[2], diff_theta_reg, color='green', label=r'$\theta$')
    ax1.plot( sol_reg[2], diff_dtheta_reg, color='orange', label=r'$\dot{\theta}$')
    ax1.set_ylabel('Regular diff')
    ax1.legend()
    ax1.grid()

    # chaotic difference
    ax2.plot( sol_chao[2], diff_theta_chao, color='blue', label=r'$\theta$')
    ax2.plot( sol_chao[2], diff_dtheta_chao, color='purple', label=r'$\dot{\theta}$')
    ax2.set_ylabel('Chaotic diff')
    ax2.legend()
    ax2.grid()

    plt.xlabel('Time')
    plt.tight_layout()
    plt.savefig('perturbation_analysis.png', dpi=300)
    plt.show()


if __name__ == "__main__":

    # Initial conditions
    theta_0 = 0.2
    theta_dot_0 = 0

    # Driving force amplitudes for chaotic and regular cases
    F_chaotic = 1.2
    F_regular = 0.5

    # Regular and chaotic cases
    sol_chao, fs_chao = run_case(F_chaotic, theta_0, theta_dot_0, view_plot=False, burn_in=True)
    sol_reg, fs_reg = run_case(F_regular, theta_0, theta_dot_0, view_plot=False, burn_in=True)

    print(f"Regular: {1/fs_reg}, Chaotic: {1/fs_chao}")

    # Overlapping plots of regular and chaotic cases
    plot_coordinates_time_series(sol_reg,"Regular", sol2=sol_chao, label2="Chaotic")
    plot_phase_space(sol_reg, F_regular, label1="Regular", sol2=sol_chao, F2=F_chaotic, label2="Chaotic", phase_plane_plot=False)
    plot_power_spectrum(sol_reg, fs1=fs_reg, label1="Regular", sol2=sol_chao, label2="Chaotic", fs2=fs_chao)

    perturbation_analysis(F_chaotic, F_regular, theta_0, theta_dot_0, perturbation=0.0001, burn_in=True)
    #perturbation_analysis(F_chaotic, F_regular, theta_0, theta_dot_0, perturbation=0.0001, burn_in=False)