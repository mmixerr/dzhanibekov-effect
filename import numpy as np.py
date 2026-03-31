import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation
from scipy.integrate import solve_ivp

# 1. Параметры параллелепипеда (Книга)
# Масса (кг)
m = 0.1
# Размеры: длина (x), ширина (y), высота (z) в метрах
# Для книги: вытянута по X (длинная), средняя по Y, маленькая по Z
Lx, Ly, Lz = 0.255, 0.102, 0.051

# Моменты инерции (кг * м^2) для параллелепипеда
# I = (m/12) * (a^2 + b^2)
I_x = (m / 12.0) * (Ly**2 + Lz**2)  # Наименьший (вращение вдоль длинной оси)
I_y = (m / 12.0) * (Lx**2 + Lz**2)  # СРЕДНИЙ (неустойчивый)
I_z = (m / 12.0) * (Lx**2 + Ly**2)  # Наибольший

print(f"Моменты инерции (кг*м²): Ix={I_x:.5f}, Iy={I_y:.5f}, Iz={I_z:.5f}")

# Главные моменты инерции в виде массива
I = np.array([I_x, I_y, I_z])


# 2. Уравнения Эйлера (динамика вращения)
def euler_equations(t, omega):
    """
    omega = [wx, wy, wz] - угловая скорость в главных осях
    d(omega)/dt = I^{-1} * (omega × (I * omega))
    """
    wx, wy, wz = omega
    # Компоненты момента
    Mx = (I_y - I_z) * wy * wz
    My = (I_z - I_x) * wz * wx
    Mz = (I_x - I_y) * wx * wy

    # Угловое ускорение
    dwx_dt = Mx / I_x
    dwy_dt = My / I_y
    dwz_dt = Mz / I_z

    return [dwx_dt, dwy_dt, dwz_dt]


# ============================================
# 3. Кинематика (кватернионы для поворота)
# ============================================
def quat_derivative(t, state):
    """
    state = [q0, q1, q2, q3, wx, wy, wz]
    dq/dt = 0.5 * q ⊗ ω
    """
    q0, q1, q2, q3, wx, wy, wz = state
    omega_vec = np.array([wx, wy, wz])

    # Кватернион вращения
    q_vec = np.array([q1, q2, q3])
    q_scalar = q0

    # Производная кватерниона: dq/dt = 0.5 * (scalar*omega + omega×q_vec, -omega·q_vec)
    dq_scalar = -0.5 * np.dot(omega_vec, q_vec)
    dq_vec = 0.5 * (q_scalar * omega_vec + np.cross(omega_vec, q_vec))

    # Получаем производные угловых скоростей из уравнений Эйлера
    dw = euler_equations(t, [wx, wy, wz])

    return [dq_scalar, dq_vec[0], dq_vec[1], dq_vec[2], dw[0], dw[1], dw[2]]


# ============================================
# 4. Начальные условия
# ============================================
# Начальная угловая скорость: вращаем в основном вокруг СРЕДНЕЙ оси Y
# Добавляем малую нестабильность, чтобы "разбудить" эффект
omega0 = np.array([1.5, 30, 1.5])  # rad/s

# Начальная ориентация (единичный кватернион)
q0 = np.array([1.0, 0.0, 0.0, 0.0])

# Вектор состояния
y0 = np.concatenate([q0, omega0])

# Время симуляции (секунд)
t_max = 3
t_eval = np.linspace(0, t_max, 500)

# Решение системы
sol = solve_ivp(quat_derivative, [0, t_max], y0, t_eval=t_eval, method='RK45', rtol=1e-8)

# Извлечение результатов
q_sol = sol.y[:4].T
omega_sol = sol.y[4:].T

# ============================================
# 5. Построение графика угловых скоростей
# ============================================
# Создаем фигуру с двумя подграфиками
fig = plt.figure(figsize=(14, 6))

# Первый подграфик: все три угловые скорости
ax1 = plt.subplot(1, 2, 1)
ax1.plot(sol.t, omega_sol[:, 0], 'b-', label='ωx (вдоль длинной оси)', linewidth=2)
ax1.plot(sol.t, omega_sol[:, 1], 'r-', label='ωy (средняя ось)', linewidth=2)
ax1.plot(sol.t, omega_sol[:, 2], 'g-', label='ωz (короткая ось)', linewidth=2)
ax1.set_xlabel('Время (с)')
ax1.set_ylabel('Угловая скорость (рад/с)')
ax1.set_title('Динамика угловых скоростей (эффект Джанибекова)')
ax1.legend()
ax1.grid(True)

# Второй подграфик: фокус на средней оси (показывает перевороты)
ax2 = plt.subplot(1, 2, 2)
ax2.plot(sol.t, omega_sol[:, 1], 'r-', linewidth=2, label='ωy (средняя ось)')
ax2.plot(sol.t, omega_sol[:, 0], 'b--', alpha=0.5, label='ωx')
ax2.plot(sol.t, omega_sol[:, 2], 'g--', alpha=0.5, label='ωz')
ax2.set_xlabel('Время (с)')
ax2.set_ylabel('Угловая скорость (рад/с)')
ax2.set_title('Периодические перевороты вокруг средней оси')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()


# ============================================
# 6. Визуализация поворота книги в 3D
# ============================================
# Функция для преобразования кватерниона в матрицу поворота
def quat_to_rotmat(q):
    q0, q1, q2, q3 = q
    R = np.array([
        [1 - 2 * (q2**2 + q3**2), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
        [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1**2 + q3**2), 2 * (q2 * q3 - q0 * q1)],
        [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1**2 + q2**2)]
    ])
    return R


# Вершины параллелепипеда (локальные координаты)
vertices = np.array([
    [-Lx / 2, -Ly / 2, -Lz / 2],
    [Lx / 2, -Ly / 2, -Lz / 2],
    [Lx / 2, Ly / 2, -Lz / 2],
    [-Lx / 2, Ly / 2, -Lz / 2],
    [-Lx / 2, -Ly / 2, Lz / 2],
    [Lx / 2, -Ly / 2, Lz / 2],
    [Lx / 2, Ly / 2, Lz / 2],
    [-Lx / 2, Ly / 2, Lz / 2]
])

# Ребра (пары индексов вершин)
edges = [
    [0, 1], [1, 2], [2, 3], [3, 0],  # нижняя грань
    [4, 5], [5, 6], [6, 7], [7, 4],  # верхняя грань
    [0, 4], [1, 5], [2, 6], [3, 7]  # боковые ребра
]

# Создаем отдельную фигуру для 3D анимации
fig3d = plt.figure(figsize=(10, 8))
ax3d = fig3d.add_subplot(111, projection='3d')
ax3d.set_xlim([-0.3, 0.3])
ax3d.set_ylim([-0.3, 0.3])
ax3d.set_zlim([-0.3, 0.3])
ax3d.set_xlabel('X (длинная ось)')
ax3d.set_ylabel('Y (средняя ось)')
ax3d.set_zlabel('Z (короткая ось)')
ax3d.set_title('Эффект Джанибекова - переворот книги в невесомости')

# Инициализация элементов (линии для ребер)
lines = []
for edge in edges:
    line, = ax3d.plot([], [], [], 'k-', linewidth=2)
    lines.append(line)

# Добавляем цветные точки на углах для лучшей визуализации
points = ax3d.scatter([], [], [], c='red', s=50)


def update(frame):
    # Получаем кватернион в текущий момент
    q = q_sol[frame]
    R = quat_to_rotmat(q)

    # Поворачиваем вершины
    vert_rot = vertices @ R.T

    # Обновляем ребра
    for i, edge in enumerate(edges):
        x = [vert_rot[edge[0], 0], vert_rot[edge[1], 0]]
        y = [vert_rot[edge[0], 1], vert_rot[edge[1], 1]]
        z = [vert_rot[edge[0], 2], vert_rot[edge[1], 2]]
        lines[i].set_data(x, y)
        lines[i].set_3d_properties(z)

    # Обновляем точки на углах
    points._offsets3d = (vert_rot[:, 0], vert_rot[:, 1], vert_rot[:, 2])

    # Добавляем оси тела для наглядности
    # Ось X (длинная) - красная
    # Ось Y (средняя) - зеленая
    # Ось Z (короткая) - синяя

    return lines + [points]


# Создание анимации
ani = FuncAnimation(fig3d, update, frames=len(sol.t), interval=20, blit=False, repeat=True)

plt.tight_layout()
plt.show()

# Опционально: сохранить анимацию (раскомментируйте для сохранения)
# from matplotlib.animation import PillowWriter
# ani.save('dzhanibekov_effect.gif', writer=PillowWriter(fps=30))
# print("Анимация сохранена как dzhanibekov_effect.gif")

# ============================================
# 7. Анализ зависимости эффекта от параметров
# ============================================
print("\n" + "=" * 60)
print("АНАЛИЗ ЗАВИСИМОСТИ ЭФФЕКТА ОТ ПАРАМЕТРОВ:")
print("=" * 60)

print(f"\n1. Отношение моментов инерции:")
print(f"   Iy/Ix = {I_y / I_x:.2f} (средний/наименьший)")
print(f"   Iz/Iy = {I_z / I_y:.2f} (наибольший/средний)")

print(f"\n2. Период переворотов (приблизительно):")
# Находим моменты смены знака ωy
sign_changes = np.where(np.diff(np.sign(omega_sol[:, 1])))[0]
if len(sign_changes) > 1:
    avg_period = np.mean(np.diff(sol.t[sign_changes])) * 2
    print(f"   T ≈ {avg_period:.2f} секунд")
    print(f"   Частота переворотов: {1 / avg_period:.1f} Гц")

print(f"   ωy0 = {omega0[1]:.1f} рад/с")
