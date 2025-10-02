import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# --------------------------
# Motor parameters (typical)
# --------------------------
R = 2.0        # armature resistance (ohm)
L = 0.5        # armature inductance (H)
Kt = 0.1       # torque constant (N·m/A)
Ke = 0.1       # back-EMF constant (V·s/rad)
J = 0.02       # rotor inertia (kg·m^2)
b = 0.002      # viscous friction (N·m·s/rad)

# Simulation parameters
dt = 0.001          # time step (s)
Tfinal = 4.0        # total sim time (s)
t = np.arange(0, Tfinal, dt)

# PID gains (tune these)
Kp = 60.0
Ki = 120.0
Kd = 0.5

# Limits
V_max = 12.0    # voltage saturation (±V_max)

# Reference: target angle (rad) -> step at t=0.5s
theta_ref = np.zeros_like(t)
theta_ref[t >= 0.5] = np.deg2rad(90)   # target 90 degrees after 0.5s

# States initialization
theta = np.zeros_like(t)   # rad
omega = np.zeros_like(t)   # rad/s
i = np.zeros_like(t)       # A
V = np.zeros_like(t)       # control voltage
u_pid = np.zeros_like(t)   # raw PID before saturation

# PID internal
integral = 0.0
prev_error = 0.0

# external load torque (zero here)
tau_load = 0.0

# Simulation loop (explicit Euler)
for k in range(1, len(t)):
    # error between desired angle and current angle
    error = theta_ref[k] - theta[k-1]

    # PID discrete
    integral_candidate = integral + error * dt
    derivative = (error - prev_error) / dt

    # compute raw PID
    u = Kp * error + Ki * integral_candidate + Kd * derivative

    # saturate voltage
    u_sat = max(-V_max, min(V_max, u))

    # Anti-windup: only accept integral update if not saturating OR integral helps move away from saturation
    if (u_sat == u) or (np.sign(u) != np.sign(u_sat)):
        integral = integral_candidate
    # else: skip integral update (simple conditional anti-windup)

    prev_error = error
    u_pid[k] = u
    V[k] = u_sat

    # Motor continuous dynamics (Euler)
    # di/dt = (V - R*i - Ke*omega) / L
    di_dt = (V[k] - R * i[k-1] - Ke * omega[k-1]) / L
    i[k] = i[k-1] + di_dt * dt

    # domega/dt = (Kt * i - b*omega - tau_load) / J
    domega_dt = (Kt * i[k] - b * omega[k-1] - tau_load) / J
    omega[k] = omega[k-1] + domega_dt * dt

    # dtheta/dt = omega
    theta[k] = theta[k-1] + omega[k] * dt

# --------------------------
# Plots
# --------------------------
plt.figure(figsize=(10,6))

plt.subplot(3,1,1)
plt.plot(t, np.rad2deg(theta), label='theta (deg)')
plt.plot(t, np.rad2deg(theta_ref), 'r--', label='ref (deg)')
plt.ylabel('Angle (deg)')
plt.legend()
plt.grid(True)

plt.subplot(3,1,2)
plt.plot(t, omega, label='omega (rad/s)')
plt.ylabel('Omega (rad/s)')
plt.legend()
plt.grid(True)

plt.subplot(3,1,3)
plt.plot(t, V, label='V applied (V)')
plt.plot(t, u_pid, label='u raw (unsat)', alpha=0.5)
plt.xlabel('Time (s)')
plt.ylabel('Voltage (V)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# --------------------------
# Animation: rotating disk
# --------------------------
fig, ax = plt.subplots(figsize=(5,5))
ax.set_aspect('equal')
ax.set_xlim(-1.2, 1.2)
ax.set_ylim(-1.2, 1.2)
circle = plt.Circle((0,0), 0.6, fill=False, lw=3)
ax.add_patch(circle)
# pointer line
(line,) = ax.plot([0, 0.6], [0, 0], lw=4)
time_text = ax.text(-1.0, 1.05, '')

def animate(i_frame):
    ang = theta[i_frame]
    x = 0.6 * np.cos(ang)
    y = 0.6 * np.sin(ang)
    line.set_data([0, x], [0, y])
    time_text.set_text(f't={t[i_frame]:.2f}s  ref={np.rad2deg(theta_ref[i_frame]):.0f}°')
    return (line, time_text)

ani = FuncAnimation(fig, animate, frames=range(0, len(t), int(1/dt/60)), interval=1000*(int(1/dt/60))*dt, blit=True)
plt.title('DC Motor Position Animation')
plt.show()
