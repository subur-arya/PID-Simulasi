import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider

# ------------------------
# Parameter simulasi
# ------------------------
tau = 0.5      # konstanta waktu motor (s)
dt = 0.05      # time step (s)
Tfinal = 10.0  # durasi simulasi (s)
t = np.arange(0, Tfinal + dt, dt)
n = len(t)

def simulate_motor(v_ref):
    """Model orde-1: dv/dt = (1/tau) * (v_ref - v).
       Mengembalikan kecepatan v(t) dan posisi x(t) (jarak)"""
    v = np.zeros(n)
    x = np.zeros(n)
    for k in range(1, n):
        dv = (1.0 / tau) * (v_ref - v[k-1])
        v[k] = v[k-1] + dv * dt
        x[k] = x[k-1] + v[k] * dt
    return v, x

# initial target & simulation
v_ref0 = 5.0
v, x_pos = simulate_motor(v_ref0)

# ------------------------
# Buat figure (plot + anim)
# ------------------------
fig = plt.figure(figsize=(10, 6))

# area plot speed
ax_plot = fig.add_axes([0.08, 0.38, 0.88, 0.56])  # [left, bottom, width, height]
line_speed, = ax_plot.plot(t, v, lw=2, label='Kecepatan (m/s)')
target_line = ax_plot.axhline(v_ref0, color='r', ls='--', label='Target')
ax_plot.set_xlim(0, Tfinal)
ax_plot.set_ylim(0, max(1.2 * v_ref0, 1.0, 15))
ax_plot.set_xlabel('Waktu (s)')
ax_plot.set_ylabel('Kecepatan (m/s)')
ax_plot.grid(True)
ax_plot.legend(loc='upper right')

# area animasi (mobil)
ax_anim = fig.add_axes([0.08, 0.08, 0.88, 0.22])
ax_anim.set_ylim(-1, 1)
ax_anim.set_xlim(0, max(1.2 * x_pos[-1], 15))
ax_anim.set_yticks([])
ax_anim.set_xlabel('Jarak (m)')

# "mobil" sebagai marker; inisialisasi dengan sequence (list) agar set_data selalu menerima sequence
car, = ax_anim.plot([x_pos[0]], [0], marker='s', markersize=18)
time_text = ax_anim.text(0.02, 0.7, '', transform=ax_anim.transAxes)

# ------------------------
# Slider untuk target v_ref
# ------------------------
ax_slider = fig.add_axes([0.2, 0.02, 0.6, 0.04])
slider = Slider(ax_slider, 'Target v (m/s)', 0.0, 15.0, valinit=v_ref0)

# global variables (dipakai oleh animate dan callback)
# (di script kecil ini penggunaan global mempermudah)
global_data = {'v': v, 'x_pos': x_pos}

def update_slider(val):
    """Callback saat slider digeser: recompute v dan posisi, update plot & axes."""
    v_ref = slider.val
    v_new, x_new = simulate_motor(v_ref)
    global_data['v'] = v_new
    global_data['x_pos'] = x_new

    # update speed plot dan target line
    line_speed.set_ydata(v_new)
    target_line.set_ydata([v_ref, v_ref])

    # adaptasi y-limit jika perlu
    ymax = max(1.2 * max(v_ref, np.max(v_new)), 1.0)
    ax_plot.set_ylim(0, ymax)

    # update animation x-limit agar area cukup luas
    ax_anim.set_xlim(0, max(1.2 * x_new[-1], 15))

    # redraw canvas
    fig.canvas.draw_idle()

slider.on_changed(update_slider)

# ------------------------
# Fungsi animasi
# ------------------------
def animate(i):
    v_arr = global_data['v']
    x_arr = global_data['x_pos']
    # pastikan index valid (animate dipanggil dengan frames=range(n))
    if i >= len(x_arr):
        i = len(x_arr) - 1
    # set_data harus diberi sequence -> gunakan list/array
    car.set_data([x_arr[i]], [0])
    time_text.set_text(f't = {t[i]:.2f} s   v = {v_arr[i]:.2f} m/s')
    return car, time_text

# ------------------------
# Jalankan animasi
# ------------------------
ani = FuncAnimation(fig, animate, frames=range(0, n), interval=dt*1000, blit=True, repeat=True)

plt.show()
