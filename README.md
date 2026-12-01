# Overview : Chaos and Fourier spectra [ODEs and FFT]

Research question: Can regular and chaotic motion be distinguished through their time series, phase-space trajectories and frequency spectra?

The aim of this project is to investigate the transition between regular and chaotic dynamics in a nonlinear driven oscillator. Consider a driven, damped pendulum described by the dimensionless equation of motion:

$$
\ddot{\theta} + q\dot{\theta} +\sin{\theta} = F\cos{\Omega t}
$$

where $\theta$ is the angular displacement, $q$ is the damping coefficient, $F$ is the driving amplitude, and $\Omega$ is the driving angular frequency.

Computational tasks: 
- Numerically solve the equation of motion for both parameter sets using a suitable numerical integration method. • Plot the angular displacement and angular velocity as functions of time. 
- Construct phase-space portraits by plotting angular velocity against angular displacement. 
- Calculate and compare the Fourier spectra of the resulting time series to identify differences between regular and chaotic motion. 
- Investigate sensitivity to initial conditions by repeating the simulations with slightly perturbed initial conditions and comparing the resulting trajectories

**Expected Outcome**:
Time series showing the evolution of angular displacement and angular velocity. Phase-space portraits illustrating the differences between regular and chaotic motion. Fourier spectra highlighting the different frequency characteristics of the two regimes. Comparisons of trajectories originating from nearby initial conditions, demonstrating the sensitivity to initial conditions associated with chaotic dynamics. A discussion of the numerical and physical characteristics that distinguish regular from chaotic behaviour
