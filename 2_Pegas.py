import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Parameter plant: m*x'' + b*x' + k*x = u
m, b, k = 1.0, 2.0, 20.0

# PID gains
Kp, Ki, Kd = 350, 300, 50

# Waktu simulasi
dt = 0.01
t = np.arange(0, 5, dt)

# Variabel untuk simpan hasil
x = np.zeros_like(t)      # posisi
x_dot = np.zeros_like(t)  # kecepatan
u = np.zeros_like(t)      # input dari PID
r = np.ones_like(t)       # referensi (target = 1)

# Variabel PID
integral = 0
prev_error = 0

# Simulasi loop
for i in range(1, len(t)):
    # Error
    error = r[i] - x[i-1]
    integral += error * dt
    derivative = (error - prev_error) / dt
    prev_error = error

    # PID controller
    u[i] = Kp * error + Ki * integral + Kd * derivative

    # Plant dynamics (Euler integration)
    x_ddot = (u[i] - b*x_dot[i-1] - k*x[i-1]) / m
    x_dot[i] = x_dot[i-1] + x_ddot * dt
    x[i] = x[i-1] + x_dot[i] * dt

# Plot hasil simulasi
plt.plot(t, r, 'r--', label='Reference')
plt.plot(t, x, 'b-', label='Output (position)')
plt.xlabel('Time (s)')
plt.ylabel('Position')
plt.title('PID Control (manual implementation)')
plt.legend()
plt.grid(True)
plt.show()
