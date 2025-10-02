import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button

# ------------------------
# Parameter fisika & simulasi
# ------------------------
m = 1.0        # massa (kg)
b = 1.0        # gesekan
dt = 0.02      # timestep (s)
Tdisplay = 20  # durasi jendela tampilan
max_steps = int(Tdisplay / dt)

# initial state
x = 0.0
v = 0.0

# PID internal
integral = 0.0
prev_error = 0.0

# actuator limit
u_min, u_max = -50.0, 50.0

# storage
time_hist, x_hist, ref_hist = [0.0], [x], [0.0]

# ------------------------
# Figure & Layout
# ------------------------
fig = plt.figure(figsize=(10, 8))

# Plot posisi vs waktu
ax_plot = fig.add_axes([0.1, 0.55, 0.85, 0.4])  # posisi lebih ke atas
line_pos, = ax_plot.plot(time_hist, x_hist, lw=2, label='x (m)')
line_ref, = ax_plot.plot(time_hist, ref_hist, 'r--', lw=1.5, label='ref (m)')
ax_plot.set_xlim(0, Tdisplay)
ax_plot.set_ylim(-1.0, 20.0)
ax_plot.set_xlabel('Time (s)')
ax_plot.set_ylabel('Position x (m)')
ax_plot.grid(True)
ax_plot.legend(loc='upper left')

# Animasi benda
ax_anim = fig.add_axes([0.1, 0.25, 0.85, 0.2])
ax_anim.set_ylim(-1.5, 1.5)
ax_anim.set_xlim(0, 20)
ax_anim.set_yticks([])
ax_anim.set_xlabel('Posisi (m)')
obj_marker, = ax_anim.plot([x], [0], marker='o', markersize=18, color='tab:blue')
time_text = ax_anim.text(0.02, 0.7, '', transform=ax_anim.transAxes)

# ------------------------
# Sliders (rapi di bawah animasi)
# ------------------------
ax_target = fig.add_axes([0.15, 0.18, 0.7, 0.03])
slider_target = Slider(ax_target, 'Target (m)', 0.0, 20.0, valinit=10.0)

ax_kp = fig.add_axes([0.15, 0.13, 0.7, 0.03])
slider_kp = Slider(ax_kp, 'Kp', 0.0, 50.0, valinit=8.0)

ax_ki = fig.add_axes([0.15, 0.08, 0.7, 0.03])
slider_ki = Slider(ax_ki, 'Ki', 0.0, 20.0, valinit=1.0)

ax_kd = fig.add_axes([0.15, 0.03, 0.7, 0.03])
slider_kd = Slider(ax_kd, 'Kd', 0.0, 20.0, valinit=1.5)

# Tombol reset
ax_button = fig.add_axes([0.88, 0.9, 0.1, 0.05])
btn_reset = Button(ax_button, 'Reset')

# ------------------------
# Fungsi simulasi PID
# ------------------------
frame_count = 0

def reset(event=None):
    global x, v, integral, prev_error, time_hist, x_hist, ref_hist, frame_count
    x, v = 0.0, 0.0
    integral, prev_error = 0.0, 0.0
    frame_count = 0
    time_hist, x_hist, ref_hist = [0.0], [x], [slider_target.val]
    line_pos.set_data(time_hist, x_hist)
    line_ref.set_data(time_hist, ref_hist)
    ax_plot.set_xlim(0, Tdisplay)
    fig.canvas.draw_idle()

btn_reset.on_clicked(reset)

def step_simulation(target, Kp, Ki, Kd):
    global x, v, integral, prev_error

    # error
    error = target - x

    # integral term
    integral += error * dt

    # derivative term
    derivative = (error - prev_error) / dt

    # PID control
    u = Kp * error + Ki * integral + Kd * derivative
    u = max(u_min, min(u_max, u))  # saturasi

    prev_error = error

    # dinamika benda
    a = (u - b * v) / m
    v_new = v + a * dt
    x_new = x + v_new * dt

    v, x = v_new, x_new
    return x, v, u

def update(frame):
    global frame_count, time_hist, x_hist, ref_hist

    # ambil dari slider
    target = slider_target.val
    Kp, Ki, Kd = slider_kp.val, slider_ki.val, slider_kd.val

    # step simulasi
    x_now, v_now, u_now = step_simulation(target, Kp, Ki, Kd)

    t_cur = frame_count * dt
    time_hist.append(t_cur)
    x_hist.append(x_now)
    ref_hist.append(target)

    if len(time_hist) > max_steps:
        time_hist = time_hist[-max_steps:]
        x_hist = x_hist[-max_steps:]
        ref_hist = ref_hist[-max_steps:]

    line_pos.set_data(time_hist, x_hist)
    line_ref.set_data(time_hist, ref_hist)
    ax_plot.set_xlim(max(0, t_cur-Tdisplay), max(Tdisplay, t_cur))
    ax_plot.set_ylim(-1.0, max(20.0, max(x_hist)*1.2))

    obj_marker.set_data([x_now], [0])
    time_text.set_text(f't={t_cur:.1f}s | x={x_now:.2f} m | target={target:.2f} m')

    frame_count += 1
    return line_pos, line_ref, obj_marker, time_text

# ------------------------
# Jalankan animasi
# ------------------------
ani = FuncAnimation(fig, update, interval=dt*1000, blit=True)
plt.show()
