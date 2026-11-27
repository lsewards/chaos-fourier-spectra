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

def plot_results(theta, theta_dot, t, fs, cartesian=False):
    def _convert_to_cartesian(theta, theta_dot):
        # Convert spherical coordinates to Cartesian coordinates
        x = np.cos(theta)
        y = np.sin(theta)

        vy = np.sin(theta_dot)
        vx = np.cos(theta_dot)
        return x, y, vx, vy

    # Compute the real FFT magnitudes of theta and theta_dot
    fft_theta_dot = abs(rfft(theta_dot))  # Remove mean to avoid DC component
    fft_theta = abs(rfft(theta))  # Remove mean to avoid DC component

    # Compute the corresponding frequencies
    freq = rfftfreq(len(theta_dot), 1/fs)  # Assuming a sampling rate of fs Hz and duration of 100 seconds

    # Find the peak frequency in the FFT of theta_dot
    peak_freq_theta_dot = freq[np.argmax(fft_theta_dot)]
    peak_freq_theta = freq[np.argmax(fft_theta)]
    print("Peak frequency in theta FFT:", peak_freq_theta)
    print("Peak frequency in theta_dot FFT:", peak_freq_theta_dot)

    #Coordinates over time plot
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

    # Spectral frequnecies of coordinites (FFT)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)

    # theta spectrum
    ax1.plot(freq, np.log(fft_theta))
    ax1.set_ylabel(r'Angular Displacement, $\theta$')
    ax1.set_yscale('log')
    ax1.grid()

    # theta_dot spectrum
    ax2.plot(freq, np.log(fft_theta_dot))
    ax2.set_ylabel(r'Angular Velocity, $\dot{\theta}$')
    ax2.set_yscale('log')
    ax2.grid()

    plt.title('Spectrum of Coordinates')
    plt.tight_layout()
    plt.xlim(0, 1)
    plt.xlabel('Frequency (Hz)')
    plt.show()

    if cartesian:
        x, y, vx, vy = _convert_to_cartesian(theta, theta_dot)

        # Simulation of pendulum
        plt.figure(figsize=(10, 8))
        plt.plot(x, y, color='blue')
        plt.plot(x[0], y[0], color='green', marker='o', markersize=10, label='Start')
        plt.plot(x[-1], y[-1], color='red', marker='o', markersize=10, label='End')
        plt.title('Pendulum Cartesian Coordinates')
        plt.ylabel('y Coordinate')
        plt.xlabel('x Coordinate')
        plt.grid()
        plt.legend()
        plt.show()

        # Cartesian phase space plots
        plt.figure(figsize=(10, 8))
        plt.title('Cartesian Coordinates in Phase Space')
        plt.scatter(x[0], vx[0], color='green', s=20, label='Start')
        plt.scatter(x[-1], vx[-1], color='red', s=20, label='End')
        plt.plot(x, vx, color='blue')
        plt.ylabel('vx Coordinate')
        plt.xlabel('x Coordinate')
        plt.legend()
        plt.grid()
        plt.show()

        plt.figure(figsize=(10, 8))
        plt.title('Cartesian Coordinates in Phase Space')
        plt.scatter(y[0], vy[0], color='green', s=0.9, label='Start')
        plt.scatter(y[-1], vy[-1], color='red', s=0.9, label='End')
        plt.plot(y, vy, color='blue')
        plt.ylabel('vy Coordinate')
        plt.xlabel('y Coordinate')
        plt.legend()
        plt.grid()
        plt.show()


    return

def generate_phase_plane_plot(chaotic = True):

    def sys_update(t, theta, dtheta, params):
        q, f, omega = params['q'], params['F'], params['omega']
        return (f * np.cos(omega * t)) - (q * dtheta) - np.sin(theta)

    if chaotic:
        F = 1.2
    else:
        F = 0.2

    params = {'q': 1/2, 'F': F, 'omega': 2/3}  # q, f, omega
    sys = ct.nlsys(sys_update , states=2, inputs=1)

    axis_limits = [-3,3,-3,3]
    ct.phase_plane_plot(sys, axis_limits, params = params, title='')
    plt.xlabel(r'Angular displacement, $\theta$')
    plt.ylabel(r'Angular velocity, $\dot{\theta}$')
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
        fs = nsteps / t_end  # Sampling frequency
        plot_results(theta, theta_dot, t, fs)

    return theta, theta_dot, t

def chaotic_motion(theta_0=0.2, theta_dot_0=0, view_plot = False):
    # chaotic  motion
    # constants
    F = 1.2
    q = 1/2
    omega = 2 / 3

    nsteps = 120000
    t_end = 100

    theta, theta_dot, t = run_simulation(theta_0, theta_dot_0, F, omega, q, t_end=t_end, nsteps=nsteps)

    if view_plot == True:
        fs = nsteps / t_end  # Sampling frequency
        plot_results(theta, theta_dot, t, fs)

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

    # Create flow diagrams of the phase space
    generate_phase_plane_plot(chaotic=True)
    generate_phase_plane_plot(chaotic=False)

