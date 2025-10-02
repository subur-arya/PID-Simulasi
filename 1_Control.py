import control as ctrl
import matplotlib.pyplot as plt

# 1. Definisi Plant: G(s) = 1 / (s^2 + 10s + 20)
num = [1]
den = [1, 10, 20]
plant = ctrl.TransferFunction(num, den)

print("Plant G(s):", plant)

# 2. Definisi PID Controller
Kp, Ki, Kd = 350, 300, 50
PID = ctrl.tf([Kd, Kp, Ki], [1, 0])  # (Kd*s^2 + Kp*s + Ki) / s

print("Controller C(s):", PID)

# 3. Closed-loop system
system = ctrl.feedback(PID * plant, 1)

# 4. Simulasi respon terhadap input step
t, y = ctrl.step_response(system)

# 5. Plot hasil
plt.figure(figsize=(8,4))
plt.plot(t, y, label="Output Response")
plt.xlabel('Time (s)')
plt.ylabel('Output')
plt.title('PID Step Response')
plt.grid(True)
plt.legend()
plt.show()
