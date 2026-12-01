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


def run_simulation( theta_0, theta_dot_0, F, omega, q, t_end, nsteps):
    """
    Run a simulation of the damped pendulum.

    Return: theta, theta_dot, t
    """
    params = (q, F, omega)
    t = np.linspace(0, t_end, nsteps)
    sol = solve_ivp(eqn, (0, t_end), [theta_0, theta_dot_0], t_eval=t, args=params)
    return sol.y[0], sol.y[1], sol.t


def plot_coordinates_time_series(theta, theta_dot, t):
    # Coordinates over time plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)

    ax1.plot( t, theta, color='green')
    ax1.set_ylabel(r'Angular Displacement, $\theta$')
    ax1.grid()

    ax2.plot( t, theta_dot, color='orange')
    ax2.set_ylabel(r'Angular Velocity, $\dot{\theta}$')
    ax2.grid()

    plt.xlabel('Time (s)')
    plt.tight_layout()
    plt.show()


def plot_phase_space(theta, theta_dot, F, phase_plane_plot=False):
    def _generate_phase_plane_plot(F):
        '''
        EXPERIMENTAL: Generate a phase plane plot using the control library's phase_plane_plot function.
        '''
        def sys_update(t, theta, dtheta, params):
            q, f, omega = params['q'], params['F'], params['omega']
            return (f * np.cos(omega * t)) - (q * dtheta) - np.sin(theta)

        params = {'q': 1 / 2, 'F': F, 'omega': 2 / 3}  # q, f, omega
        sys = ct.nlsys(sys_update, states=2, inputs=1)

        axis_limits = [-3, 3, -3, 3]
        ct.phase_plane_plot(sys, axis_limits, params=params, title='',
                            plot_streamlines=True, plot_vectorfield=True,
                            plot_equilpoints=True, plot_separatrices=False)
        plt.xlabel(r'Angular displacement, $\theta$')
        plt.ylabel(r'Angular velocity, $\dot{\theta}$')
        plt.show()

    if phase_plane_plot:
        _generate_phase_plane_plot(F)

    # Coordinates in phase space
    plt.figure(figsize=(10, 8))
    plt.title('Coordinates in Phase Space')
    plt.scatter(theta[0], theta_dot[0], color='green', s=100, label='Start')
    plt.scatter(theta[-1], theta_dot[-1], color='red', s=100, label='End')
    plt.plot(theta, theta_dot, color='blue')
    plt.ylabel('Angular Velocity')
    plt.xlabel('Angular Displacement')
    plt.legend()
    plt.grid()
    plt.show()


def plot_power_spectrum(theta, theta_dot, fs):
    # Compute the real FFT magnitudes of theta and theta_dot
    fft_theta_dot = abs(rfft(theta_dot))
    fft_theta = abs(rfft(theta))

    # Compute the corresponding frequencies
    freq = rfftfreq(len(theta_dot), 1/fs)  # Assuming a sampling rate of fs Hz and duration of 100 seconds

    # Find the peak frequency in the FFT of theta_dot
    peak_freq_theta_dot = freq[np.argmax(fft_theta_dot)]
    peak_freq_theta = freq[np.argmax(fft_theta)]
    print("Peak frequency in theta FFT:", peak_freq_theta)
    print("Peak frequency in theta_dot FFT:", peak_freq_theta_dot)

    # Spectral frequnecies of coordinites (FFT)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)

    # theta spectrum
    ax1.plot(freq, fft_theta, color='green')
    ax1.set_ylabel(r'FFT of $\theta (t)$')
    ax1.set_yscale('log')
    ax1.grid()

    # theta_dot spectrum
    ax2.plot(freq, fft_theta_dot, color='orange')
    ax2.set_ylabel(r'FFT of $\dot{\theta} (t)$')
    ax2.set_yscale('log')
    ax2.grid()

    plt.xlim(0, 1)
    plt.xlabel('Frequency (Hz)')
    plt.tight_layout()
    plt.show()



def run_case(F, theta_0, theta_dot_0, burn_in = False, view_plot = False):
    # constants

    q = 1/2
    omega = 2 / 3

    nsteps = 120000
    t_end = 100

    theta, theta_dot, t = run_simulation(theta_0, theta_dot_0, F, omega, q, t_end=t_end, nsteps=nsteps)

    # discard initla instabilities (burn-in)
    if burn_in:
        burn_in_steps = int(nsteps * 0.205)

        theta = theta[burn_in_steps:]
        theta_dot = theta_dot[burn_in_steps:]
        t = t[burn_in_steps:]

    if view_plot:
        fs = nsteps / t_end  # Sampling frequency
        plot_coordinates_time_series(theta, theta_dot, t)
        plot_phase_space(theta, theta_dot, F, phase_plane_plot=False)
        plot_power_spectrum(theta, theta_dot, fs)

    return theta, theta_dot, t




def perturbation_analysis(F_chaotic, F_regular, theta_0, theta_dot_0, perturbation=0.0001):

    # unperturbed cases
    theta_reg , theta_dot_reg, t  = run_case(F_regular, theta_0, theta_dot_0, burn_in=True)
    theta_chao, theta_dot_chao, _ = run_case(F_chaotic, theta_0, theta_dot_0, burn_in=True)

    # perturbed cases
    petheta_0 = theta_0 + perturbation

    ptheta_reg, ptheta_dot_reg, p_t =  run_case(F_regular, petheta_0, theta_dot_0, burn_in=True)
    ptheta_chao, ptheta_dot_chao, _  = run_case(F_chaotic, petheta_0, theta_dot_0, burn_in=True)

    # Compute the differences between perturbed and unperturbed solutions for both cases
    diff_theta_reg = np.abs(theta_reg - ptheta_reg)
    diff_theta_dot_reg = np.abs(theta_dot_reg - ptheta_dot_reg)

    diff_theta_chao = np.abs(theta_chao - ptheta_chao)
    diff_theta_dot_chao = np.abs(theta_dot_chao - ptheta_dot_chao)

    # Plot the differences for both cases
    plt.figure(figsize=(8, 6))
    plt.title('Regular motion - Difference in perturbed and unperturbed')
    plt.plot(t, diff_theta_reg, color='orange', label='angular displacement')
    plt.plot(t, diff_theta_dot_reg, color='blue', label='angular velocity')
    plt.xlabel('Time (s)')
    plt.ylabel(r'$sol_{unperturbed} - sol_{perturbed}$')
    plt.grid()
    plt.legend()
    plt.show()

    plt.figure(figsize=(8, 6))
    plt.title('Chaotic motion - Difference in perturbed and unperturbed')
    plt.plot(t, diff_theta_chao, color='orange', label='angular displacement')
    plt.plot(t, diff_theta_dot_chao, color='blue', label='angular velocity')
    plt.xlabel('Time (s)')
    plt.ylabel(r'$sol_{unperturbed} - sol_{perturbed}$')
    plt.grid()
    plt.legend()
    plt.show()


if __name__ == "__main__":

    theta_0 = 0.2
    theta_dot_0 = 0

    F_chaotic = 1.2
    F_regular = 0.5

    # Regular and chaotic cases
    run_case(F_regular, theta_0, theta_dot_0, view_plot=True, burn_in=True)
    run_case(F_chaotic, theta_0, theta_dot_0, view_plot=True, burn_in=True)

    perturbation_analysis(F_chaotic, F_regular, theta_0, theta_dot_0, perturbation=0.0001)