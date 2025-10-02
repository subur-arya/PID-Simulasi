import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon
from matplotlib.widgets import Slider, Button

# ------------------------
# Parameter fisika
# ------------------------
m = 1.0      # massa
I = 0.5      # momen inersia (rotasi)
b = 0.5      # gesekan translasi
br = 0.2     # gesekan rotasi
dt = 0.02
Tdisplay = 20
max_steps = int(Tdisplay / dt)

# state awal
x, y, theta = 0.0, 0.0, 0.0
vx, vy, omega = 0.0, 0.0, 0.0

# PID internal
integral_x, integral_y, integral_theta = 0.0, 0.0, 0.0
prev_error_x, prev_error_y, prev_error_theta = 0.0, 0.0, 0.0

u_min, u_max = -50.0, 50.0
ur_min, ur_max = -20.0, 20.0

# history
time_hist, x_hist, y_hist, th_hist = [0.0], [x], [y], [theta]

# ------------------------
# Figure
# ------------------------
fig = plt.figure(figsize=(10, 8))
ax = fig.add_axes([0.1, 0.35, 0.8, 0.6])

# target marker
target_marker, = ax.plot([0], [0], 'rx', markersize=12, label="Target Pos")

# object (panah segitiga)
L = 0.5
triangle = Polygon([[0,0],[L,-L/2],[L,L/2]], closed=True, color='blue')
ax.add_patch(triangle)

traj_line, = ax.plot([], [], 'b-', lw=1, label="Trajectory")

ax.set_xlim(-5, 20)
ax.set_ylim(-5, 20)
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_title("3DOF PID Control (x, y, θ)")
ax.grid(True)
ax.legend(loc="upper left")
time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes)

# ------------------------
# Sliders
# ------------------------
ax_tx = fig.add_axes([0.15, 0.25, 0.7, 0.03])
slider_tx = Slider(ax_tx, "Target X", 0, 20, valinit=10)

ax_ty = fig.add_axes([0.15, 0.20, 0.7, 0.03])
slider_ty = Slider(ax_ty, "Target Y", 0, 20, valinit=10)

ax_ttheta = fig.add_axes([0.15, 0.15, 0.7, 0.03])
slider_ttheta = Slider(ax_ttheta, "Target θ (deg)", -180, 180, valinit=0)

ax_kp = fig.add_axes([0.15, 0.10, 0.7, 0.03])
slider_kp = Slider(ax_kp, "Kp", 0, 50, valinit=8)

ax_ki = fig.add_axes([0.15, 0.05, 0.7, 0.03])
slider_ki = Slider(ax_ki, "Ki", 0, 20, valinit=1)

ax_kd = fig.add_axes([0.15, 0.00, 0.7, 0.03])
slider_kd = Slider(ax_kd, "Kd", 0, 20, valinit=1.5)

# Tombol reset
ax_button = fig.add_axes([0.88, 0.9, 0.1, 0.05])
btn_reset = Button(ax_button, "Reset")

# ------------------------
# Fungsi
# ------------------------
frame_count = 0

def reset(event=None):
    global x, y, theta, vx, vy, omega
    global integral_x, integral_y, integral_theta
    global prev_error_x, prev_error_y, prev_error_theta
    global time_hist, x_hist, y_hist, th_hist, frame_count

    x, y, theta = 0.0, 0.0, 0.0
    vx, vy, omega = 0.0, 0.0, 0.0
    integral_x = integral_y = integral_theta = 0.0
    prev_error_x = prev_error_y = prev_error_theta = 0.0
    frame_count = 0
    time_hist, x_hist, y_hist, th_hist = [0.0], [x], [y], [theta]
    traj_line.set_data([], [])
    fig.canvas.draw_idle()

btn_reset.on_clicked(reset)

def step_pid(tx, ty, ttheta, Kp, Ki, Kd):
    global x, y, theta, vx, vy, omega
    global integral_x, integral_y, integral_theta
    global prev_error_x, prev_error_y, prev_error_theta

    # error
    ex, ey = tx - x, ty - y
    etheta = (np.deg2rad(ttheta) - theta + np.pi) % (2*np.pi) - np.pi

    # integral
    integral_x += ex*dt
    integral_y += ey*dt
    integral_theta += etheta*dt

    # derivative
    dex = (ex - prev_error_x)/dt
    dey = (ey - prev_error_y)/dt
    deth = (etheta - prev_error_theta)/dt

    # PID control
    ux = Kp*ex + Ki*integral_x + Kd*dex
    uy = Kp*ey + Ki*integral_y + Kd*dey
    ut = Kp*etheta + Ki*integral_theta + Kd*deth

    ux = np.clip(ux, u_min, u_max)
    uy = np.clip(uy, u_min, u_max)
    ut = np.clip(ut, ur_min, ur_max)

    prev_error_x, prev_error_y, prev_error_theta = ex, ey, etheta

    # update translasi
    ax = (ux - b*vx)/m
    ay = (uy - b*vy)/m
    vx += ax*dt
    vy += ay*dt
    x += vx*dt
    y += vy*dt

    # update rotasi
    alpha = (ut - br*omega)/I
    omega += alpha*dt
    theta += omega*dt

    return x, y, theta

def update(frame):
    global frame_count, time_hist, x_hist, y_hist, th_hist

    tx, ty, ttheta = slider_tx.val, slider_ty.val, slider_ttheta.val
    Kp, Ki, Kd = slider_kp.val, slider_ki.val, slider_kd.val

    x_now, y_now, th_now = step_pid(tx, ty, ttheta, Kp, Ki, Kd)

    t_cur = frame_count*dt
    time_hist.append(t_cur)
    x_hist.append(x_now)
    y_hist.append(y_now)
    th_hist.append(th_now)

    if len(time_hist) > max_steps:
        time_hist = time_hist[-max_steps:]
        x_hist = x_hist[-max_steps:]
        y_hist = y_hist[-max_steps:]
        th_hist = th_hist[-max_steps:]

    # update trajectory
    traj_line.set_data(x_hist, y_hist)
    target_marker.set_data([tx], [ty])

    # update object segitiga dengan rotasi
    tri_coords = np.array([[0.7,0],[ -0.5,-0.3],[ -0.5,0.3]])
    R = np.array([[np.cos(th_now), -np.sin(th_now)],
                  [np.sin(th_now),  np.cos(th_now)]])
    tri_rot = tri_coords.dot(R.T) + np.array([x_now, y_now])
    triangle.set_xy(tri_rot)

    time_text.set_text(f"t={t_cur:.1f}s | pos=({x_now:.2f},{y_now:.2f}) | θ={np.rad2deg(th_now):.1f}°")

    frame_count += 1
    return traj_line, triangle, target_marker, time_text

# ------------------------
# Run
# ------------------------
ani = FuncAnimation(fig, update, interval=dt*1000, blit=True)
plt.show()
