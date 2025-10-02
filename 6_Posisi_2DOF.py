import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button

# ------------------------
# Parameter fisika & simulasi
# ------------------------
m = 1.0      # massa
b = 0.5      # gesekan
dt = 0.02    # timestep
Tdisplay = 20
max_steps = int(Tdisplay / dt)

# state awal
x, y = 0.0, 0.0
vx, vy = 0.0, 0.0

# PID internal
integral_x, integral_y = 0.0, 0.0
prev_error_x, prev_error_y = 0.0, 0.0

# actuator limit
u_min, u_max = -50.0, 50.0

# storage
time_hist, x_hist, y_hist, refx_hist, refy_hist = [0.0], [x], [y], [0.0], [0.0]

# ------------------------
# Figure & Layout
# ------------------------
fig = plt.figure(figsize=(10, 8))

# Trajectory plot
ax_traj = fig.add_axes([0.1, 0.35, 0.8, 0.6])
traj_line, = ax_traj.plot(x_hist, y_hist, lw=2, label='Trajectory')
target_point, = ax_traj.plot([0], [0], 'rx', markersize=12, label='Target')
obj_marker, = ax_traj.plot([x], [y], 'bo', markersize=10)
ax_traj.set_xlim(-5, 20)
ax_traj.set_ylim(-5, 20)
ax_traj.set_xlabel('X (m)')
ax_traj.set_ylabel('Y (m)')
ax_traj.set_title('2D PID Control')
ax_traj.grid(True)
ax_traj.legend(loc="upper left")

time_text = ax_traj.text(0.02, 0.95, '', transform=ax_traj.transAxes)

# ------------------------
# Sliders
# ------------------------
ax_tx = fig.add_axes([0.15, 0.25, 0.7, 0.03])
slider_tx = Slider(ax_tx, 'Target X', 0.0, 20.0, valinit=10.0)

ax_ty = fig.add_axes([0.15, 0.20, 0.7, 0.03])
slider_ty = Slider(ax_ty, 'Target Y', 0.0, 20.0, valinit=10.0)

ax_kp = fig.add_axes([0.15, 0.15, 0.7, 0.03])
slider_kp = Slider(ax_kp, 'Kp', 0.0, 50.0, valinit=8.0)

ax_ki = fig.add_axes([0.15, 0.10, 0.7, 0.03])
slider_ki = Slider(ax_ki, 'Ki', 0.0, 20.0, valinit=1.0)

ax_kd = fig.add_axes([0.15, 0.05, 0.7, 0.03])
slider_kd = Slider(ax_kd, 'Kd', 0.0, 20.0, valinit=1.5)

# Tombol reset
ax_button = fig.add_axes([0.88, 0.9, 0.1, 0.05])
btn_reset = Button(ax_button, 'Reset')

# ------------------------
# Fungsi Simulasi PID
# ------------------------
frame_count = 0

def reset(event=None):
    global x, y, vx, vy
    global integral_x, integral_y, prev_error_x, prev_error_y
    global time_hist, x_hist, y_hist, refx_hist, refy_hist, frame_count

    x, y, vx, vy = 0.0, 0.0, 0.0, 0.0
    integral_x, integral_y, prev_error_x, prev_error_y = 0.0, 0.0, 0.0, 0.0
    frame_count = 0
    time_hist, x_hist, y_hist, refx_hist, refy_hist = [0.0], [x], [y], [slider_tx.val], [slider_ty.val]
    traj_line.set_data(x_hist, y_hist)
    obj_marker.set_data([x], [y])
    target_point.set_data([slider_tx.val], [slider_ty.val])
    fig.canvas.draw_idle()

btn_reset.on_clicked(reset)

def step_pid(target_x, target_y, Kp, Ki, Kd):
    global x, y, vx, vy, integral_x, integral_y, prev_error_x, prev_error_y

    # Error
    ex = target_x - x
    ey = target_y - y

    # Integral
    integral_x += ex * dt
    integral_y += ey * dt

    # Derivative
    dx = (ex - prev_error_x) / dt
    dy = (ey - prev_error_y) / dt

    # PID
    ux = Kp*ex + Ki*integral_x + Kd*dx
    uy = Kp*ey + Ki*integral_y + Kd*dy

    # saturasi
    ux = max(u_min, min(u_max, ux))
    uy = max(u_min, min(u_max, uy))

    prev_error_x, prev_error_y = ex, ey

    # Dinamika benda
    ax = (ux - b*vx) / m
    ay = (uy - b*vy) / m

    vx += ax * dt
    vy += ay * dt
    x_new = x + vx * dt
    y_new = y + vy * dt

    x, y = x_new, y_new
    return x, y

def update(frame):
    global frame_count, time_hist, x_hist, y_hist, refx_hist, refy_hist

    # ambil dari slider
    tx, ty = slider_tx.val, slider_ty.val
    Kp, Ki, Kd = slider_kp.val, slider_ki.val, slider_kd.val

    # step simulasi
    x_now, y_now = step_pid(tx, ty, Kp, Ki, Kd)

    t_cur = frame_count * dt
    time_hist.append(t_cur)
    x_hist.append(x_now)
    y_hist.append(y_now)
    refx_hist.append(tx)
    refy_hist.append(ty)

    if len(time_hist) > max_steps:
        time_hist = time_hist[-max_steps:]
        x_hist = x_hist[-max_steps:]
        y_hist = y_hist[-max_steps:]
        refx_hist = refx_hist[-max_steps:]
        refy_hist = refy_hist[-max_steps:]

    traj_line.set_data(x_hist, y_hist)
    obj_marker.set_data([x_now], [y_now])
    target_point.set_data([tx], [ty])

    ax_traj.set_xlim(-1, 20)
    ax_traj.set_ylim(-1, 20)

    time_text.set_text(f't={t_cur:.1f}s | (x,y)=({x_now:.2f},{y_now:.2f}) | target=({tx:.1f},{ty:.1f})')

    frame_count += 1
    return traj_line, obj_marker, target_point, time_text

# ------------------------
# Jalankan animasi
# ------------------------
ani = FuncAnimation(fig, update, interval=dt*1000, blit=True)
plt.show()
