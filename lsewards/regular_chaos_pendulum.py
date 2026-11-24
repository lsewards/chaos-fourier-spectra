import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy import fftpack

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from numpy.fft import rfft, rfftfreq

def eqn(t, variables, q,f,omega):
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

def plot_results(theta, theta_dot, t):
    def _convert_to_cartesian(theta, theta_dot):
        # Convert spherical coordinates to Cartesian coordinates
        x = np.cos(theta)
        y = np.sin(theta)

        vy = np.sin(theta_dot)
        vx = np.cos(theta_dot)
        return x, y, vx, vy

    # Compute the FFT of theta and theta_dot
    fft_theta_dot = rfft(theta_dot)
    fft_theta = rfft(theta)

    # Compute the corresponding frequencies
    freq = rfftfreq(len(theta_dot))

    peak_freq = freq[np.argmax(np.abs(fft_theta_dot))]
    print(peak_freq)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    ax1.plot( t, theta, color='green')
    ax1.set_ylabel(r'Angular Displacement, $\theta$')
    ax1.grid()
    ax2.plot( t, theta_dot, color='orange')
    ax2.set_ylabel(r'Angular Velocity, $\dot{\theta}$')
    ax2.grid()
    plt.title('Coordinates vs Time')
    plt.tight_layout()
    plt.xlabel('Time (s)')
    plt.show()

    plt.figure(figsize=(10, 8))
    plt.title('Coordinates in Phase Space')
    plt.plot(theta, theta_dot, color='blue')
    plt.ylabel('Angular Velocity')
    plt.xlabel('Angular Displacement')
    plt.grid()
    plt.show()

    # plt.figure(figsize=(10, 8))
    # plt.title('Frequency Spectrum of Angular Velocity')
    # plt.stem(freq, np.abs(fft_theta_dot), label = r'$\dot{\theta}$ fft')  # using plt.stem
    # plt.stem(freq, np.abs(fft_theta), label = r'$\theta$ fft')  # using plt.stem
    # plt.xlabel('Frequency (Hz)')
    # plt.ylabel('Amplitude')
    # plt.legend()
    # # plt.xlim(0, 0.206)
    # plt.grid()
    # plt.show()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    ax1.stem(freq, np.abs(fft_theta))
    ax1.set_ylabel(r'Angular Displacement, $\theta$')
    ax1.grid()
    ax2.stem(freq, np.abs(fft_theta_dot))
    ax2.set_ylabel(r'Angular Velocity, $\dot{\theta}$')
    ax2.grid()
    plt.title('Spectrum of Coordinates')
    plt.tight_layout()
    plt.xlabel('Frequency (Hz)')
    plt.show()

    return

def regular_motion(theta_0=0.2, theta_dot_0=0, view_plot = False):
    # regular  motion
    #constants
    F = 0.2
    omega = 2 / 3
    q = 1 / 2

    # simulation parameters
    t_end = 100
    nsteps = 120000

    theta, theta_dot, t = run_simulation(theta_0, theta_dot_0, F, omega, q, t_end=t_end, nsteps=nsteps)

    if view_plot == True:
        plot_results(theta, theta_dot, t)

    return theta, theta_dot, t

def chaotic_motion(theta_0=0.2, theta_dot_0=0, view_plot = False):
    # chaotic  motion
    # constants
    F = 1.2
    q = 1/2
    omega = 2 / 3

    nsteps = 120000
    t_end = 2400

    theta, theta_dot, t = run_simulation(theta_0, theta_dot_0, F, omega, q, t_end=t_end, nsteps=nsteps)

    if view_plot == True:
        plot_results(theta, theta_dot, t)

    return theta, theta_dot, t

if __name__ == "__main__":
    # unperturbed cases
    theta_reg , theta_dot_reg, t  = regular_motion(view_plot=True)
    theta_chao, theta_dot_chao, _ = chaotic_motion(view_plot=True)

    # perturbed cases
    ptheta_reg, ptheta_dot_reg, p_t = regular_motion( theta_0=0.2001, theta_dot_0=0)
    ptheta_chao, ptheta_dot_chao, _  = chaotic_motion(theta_0=0.2001, theta_dot_0=0)


    diff_theta_reg = np.abs(theta_reg - ptheta_reg)
    diff_theta_dot_reg = np.abs(theta_dot_reg - ptheta_dot_reg)

    diff_theta_chao = np.abs(theta_chao - ptheta_chao)
    diff_theta_dot_chao = np.abs(theta_dot_chao - ptheta_dot_chao)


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