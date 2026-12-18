import os
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# 1. Выбор режима: историческая посадка (HIST) или полёт на Муну в KSP
# =============================================================================
MODE = "KSP"                       # переключатель: "KSP" или "HIST"
USE_TARGET = (MODE == "HIST")      # наводиться на цель только в HIST
CSV_PATH = "luna17_telemetry_20261216_194610.csv"

G0 = 9.80665  # стандартное ускорение свободного падения для перевода Isp -> скорость истечения

if MODE == "KSP":
    # Параметры Муны (KSP)
    MU = 6.5138398e10          # гравитационный параметр, м^3/с^2
    R = 200000.0               # радиус Муны, м

    M_DRY = 3572.0             # сухая масса посадочного модуля, кг
    M_FUEL = 1944.0            # запас топлива, кг
    M0 = M_DRY + M_FUEL

    ISP = 314.5                # эффективный удельный импульс трёх двигателей, с
    T_MAX = 24000.0            # максимальная тяга, Н
    T_MIN = 0.0                # минимальная тяга (в KSP двигатель можно выключить)

    HOLD_ALT_PHASE1 = False    # в KSP на первой фазе просто гасим скорость, без удержания высоты
    H_START = 17031.8          # начальная высота, м
    V_START = 537.974          # начальная скорость, м/с
    V_R_START = 0.961          # радиальная составляющая скорости, м/с
    ANGLE_OFFSET = 0.0         # смещение старта относительно цели, м
else:
    # Параметры Луны (историческая постановка)
    MU = 4902.8e9              # гравитационный параметр Луны, м^3/с^2
    R = 1737.4e3               # радиус Луны, м

    M_DRY = 1900.0             # сухая масса, кг
    M_FUEL = 2200.0            # запас топлива, кг
    M0 = M_DRY + M_FUEL

    ISP = 310.0                # условный удельный импульс, с
    T_MAX = 25000.0            # максимальная тяга, Н
    T_MIN = 750 * 9.80665      # минимальная тяга, Н (~7.35 кН)

    HOLD_ALT_PHASE1 = True     # на первой фазе удерживаем высоту, гася горизонтальную скорость
    H_START = 19000.0          # начальная высота (перицентр орбиты), м
    V_START = 1686.0           # начальная скорость, м/с
    V_R_START = 0.0            # радиальная скорость на старте, м/с
    ANGLE_OFFSET = 230000.0    # смещение старта по орбите от цели, м


# =============================================================================
# 2. Адаптивные пороги управления под конкретное небесное тело
# =============================================================================
def compute_adaptive_params(mu, radius, h_start, t_max, m0, mode):
    """
    Вычисляет характерные масштабы (гравитация, орбитальная скорость,
    тормозное ускорение, высота торможения) и пороги управления как их доли.
    Так при смене планеты пороги пересчитываются автоматически.
    """
    g_surface = mu / radius ** 2
    v_orbital = np.sqrt(mu / (radius + h_start))   # первая космическая на высоте старта
    a_thrust_max = t_max / m0
    # Чистое тормозное ускорение с защитой от отрицательного значения
    a_brake = max(a_thrust_max - g_surface, 0.1 * a_thrust_max)
    # Характерная высота торможения: оценка пути, пока гасится орбитальная скорость
    h_brake = v_orbital ** 2 / (2.0 * a_brake)

    # Эмпирические доли: подобраны так, чтобы для Луны и Муны получались
    # привычные пороги ~100 м/с, ~500 м, ~150 м/с
    if mode == "HIST":
        c_vh, c_h, c_vcap = 0.06, 0.0016, 0.09
    else:
        c_vh, c_h, c_vcap = 0.18, 0.009, 0.27

    return {
        "g_surface": g_surface,
        "v_orbital": v_orbital,
        "a_thrust": a_thrust_max,
        "a_brake": a_brake,
        "h_brake": h_brake,
        "v_h_threshold": c_vh * v_orbital,   # ниже этой горизонтальной скорости переходим к глиссаде
        "h_terminal": c_h * h_brake,         # высота, с которой перестаём тянуть к цели по горизонтали
        "v_des_cap": c_vcap * v_orbital,     # ограничение вертикальной скорости при снижении
        "glide_accel": 0.9236 * g_surface,   # желаемое ускорение на глиссаде (~1.5 м/с^2)
        "k_alt_gain": 5.0 * np.sqrt(g_surface / 1.62415),  # коэффициент обратной связи, нормированный на лунную g
    }

ADAPT = compute_adaptive_params(MU, R, H_START, T_MAX, M0, MODE)
V_H_THRESHOLD = ADAPT["v_h_threshold"]
H_TERMINAL = ADAPT["h_terminal"]
V_DESC_CAP = ADAPT["v_des_cap"]
A_GLIDE = ADAPT["glide_accel"]
K_ALT = ADAPT["k_alt_gain"]


# =============================================================================
# 3. Целевая точка и начальное состояние
# =============================================================================
TARGET_LAT = np.radians(38.0)    # широта цели (Море Дождей)
TARGET_LON = np.radians(-35.0)   # долгота цели

# Единичный вектор направления на цель из сферических координат
u_target = np.array([
    np.cos(TARGET_LAT) * np.cos(TARGET_LON),
    np.cos(TARGET_LAT) * np.sin(TARGET_LON),
    np.sin(TARGET_LAT),
])
TARGET_POS = u_target * R
z_axis = np.array([0.0, 0.0, 1.0])

if MODE == "HIST":
    # Смещаем стартовую точку по орбите от цели на заданный угол (поворот вокруг оси Z)
    angle_offset = ANGLE_OFFSET / R
    u_start = (
        u_target * np.cos(angle_offset)
        - np.cross(z_axis, u_target) * np.sin(angle_offset)
    )
    u_start /= np.linalg.norm(u_start)

    r_vec_0 = u_start * (R + H_START)
    # Скорость направлена по касательной: перпендикулярно оси Z и радиус-вектору
    v_dir = np.cross(z_axis, u_start)
    v_dir /= np.linalg.norm(v_dir)
    v_vec_0 = v_dir * V_START
else:
    # В KSP стартуем из точки над осью Y; скорость раскладываем на горизонталь и радиальную часть
    r_vec_0 = np.array([0.0, R + H_START, 0.0])
    u_r_0 = r_vec_0 / np.linalg.norm(r_vec_0)
    v_h_dir = np.array([1.0, 0.0, 0.0])
    v_h_start = np.sqrt(max(V_START ** 2 - V_R_START ** 2, 0.0))
    v_vec_0 = v_h_start * v_h_dir + V_R_START * u_r_0

# Вектор состояния: [x, y, z, vx, vy, vz, масса]
state0 = np.concatenate([r_vec_0, v_vec_0, [M0]])


# =============================================================================
# 4. Алгоритм управления тягой
# =============================================================================
def get_thrust(state):
    """
    Возвращает вектор тяги (Н) и её модуль (Н) для текущего состояния.
    Управление разбито на два этапа:
      1) гашение горизонтальной скорости;
      2) глиссада с вертикальным торможением и мягким доведением до цели.
    """
    r_vec = state[0:3]
    v_vec = state[3:6]
    m = state[6]

    # Если топливо почти кончилось, двигатель выключаем
    if m <= M_DRY + 0.1:
        return np.zeros(3), 0.0

    r_mag = np.linalg.norm(r_vec)
    h = r_mag - R
    g_local = MU / r_mag ** 2

    # Локальный базис: радиальное направление, радиальная и горизонтальная скорость
    u_r = r_vec / r_mag
    v_r = np.dot(v_vec, u_r)
    v_h_vec = v_vec - v_r * u_r
    v_h = np.linalg.norm(v_h_vec)
    v_mag = np.linalg.norm(v_vec)

    # -------------------------------------------------------------------------
    # Этап 1: гасим горизонтальную скорость, пока она больше порога
    # -------------------------------------------------------------------------
    if v_h > V_H_THRESHOLD:
        if HOLD_ALT_PHASE1:
            # HIST: удерживаем высоту, наклоняя тягу вверх на угол phi,
            # чтобы компенсировать эффективную гравитацию (с учётом центробежной)
            u_h = v_h_vec / max(v_h, 1e-9)
            g_eff = g_local - v_h ** 2 / r_mag
            sin_phi = np.clip(m * g_eff / T_MAX, 0.0, 1.0)
            cos_phi = np.sqrt(max(0.0, 1.0 - sin_phi ** 2))
            thrust_dir = -u_h * cos_phi + u_r * sin_phi
            return thrust_dir * T_MAX, T_MAX
        else:
            # KSP: просто тормозим против полного вектора скорости
            if v_mag > 0.1:
                thrust_dir = -v_vec / v_mag
            else:
                thrust_dir = u_r
            return thrust_dir * T_MAX, T_MAX

    # -------------------------------------------------------------------------
    # Этап 2: глиссада (вертикальное снижение + горизонтальное доведение)
    # -------------------------------------------------------------------------
    # Желаемая вертикальная скорость: sqrt(2*a*h + vf^2), 2.25 = 1.5^2
    v_des = -np.clip(np.sqrt(2.0 * A_GLIDE * max(h, 0.1) + 2.25), 0.0, V_DESC_CAP)

    # Обратная связь по вертикали: компенсируем локальную гравитацию и тянем к v_des
    a_vert = g_local + K_ALT * (v_des - v_r)
    F_vert = np.clip(m * a_vert, 0.0, T_MAX)

    # Горизонтальная составляющая: гасим остаточную скорость и (в HIST) тянем к цели
    a_horiz_vec = -1.5 * v_h_vec
    if USE_TARGET:
        delta_r = TARGET_POS - r_vec
        delta_r_h = delta_r - np.dot(delta_r, u_r) * u_r
        a_horiz_vec = a_horiz_vec + 0.00005 * delta_r_h

    F_horiz = m * np.linalg.norm(a_horiz_vec)

    # На финальной высоте перестаём тратить тягу на горизонтальное доведение
    if h < H_TERMINAL:
        F_horiz = 0.0
    else:
        F_horiz_max = np.sqrt(max(0.0, T_MAX ** 2 - F_vert ** 2))
        F_horiz = min(F_horiz, F_horiz_max)

    T_mag = np.sqrt(F_vert ** 2 + F_horiz ** 2)

    if np.linalg.norm(a_horiz_vec) > 1e-5 and h >= H_TERMINAL:
        u_h = a_horiz_vec / np.linalg.norm(a_horiz_vec)
    else:
        u_h = np.zeros(3)

    if T_mag > 1e-5:
        thrust_dir = u_r * (F_vert / T_mag) + u_h * (F_horiz / T_mag)
    else:
        thrust_dir = u_r

    return thrust_dir * T_mag, T_mag


def rhs(state):
    """Правые части системы ОДУ: гравитация, тяга и расход массы."""
    r_vec = state[0:3]
    v_vec = state[3:6]
    m = state[6]
    r_mag = np.linalg.norm(r_vec)

    a_grav = -MU * r_vec / r_mag ** 3
    T_vec, T_mag = get_thrust(state)

    if m <= M_DRY + 0.1:
        T_vec = np.zeros(3)
        T_mag = 0.0

    a_thrust = T_vec / max(m, 1.0)
    dm_dt = -T_mag / (ISP * G0)

    # Не позволяем массе уйти ниже сухой за один шаг
    if m + dm_dt * 0.05 < M_DRY:
        dm_dt = 0.0

    return np.concatenate([v_vec, a_grav + a_thrust, [dm_dt]])


def rk4_step(state, dt):
    """Один шаг метода Рунге–Кутты 4-го порядка."""
    k1 = rhs(state)
    k2 = rhs(state + 0.5 * dt * k1)
    k3 = rhs(state + 0.5 * dt * k2)
    k4 = rhs(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


# =============================================================================
# 5. Численное интегрирование
# =============================================================================
dt = 0.05
max_steps = 200000
states = np.zeros((max_steps, 7))
thrusts_kn = np.zeros(max_steps)

states[0] = state0
state = state0.copy()
t = 0.0
step = 0

while step < max_steps - 1:
    r_mag = np.linalg.norm(state[0:3])
    h = r_mag - R

    _, T_mag = get_thrust(state)
    thrusts_kn[step] = T_mag / 1000.0

    if h <= 0.0:
        # Касание: принудительно ставим аппарат на поверхность
        state[0:3] = state[0:3] / r_mag * R
        states[step] = state
        break

    state = rk4_step(state, dt)
    step += 1
    t += dt
    states[step] = state

states = states[:step + 1]
thrusts_kn = thrusts_kn[:step + 1]
time_min = np.arange(len(states)) * dt / 60.0

altitude_km = (np.linalg.norm(states[:, 0:3], axis=1) - R) / 1000.0
speed_ms = np.linalg.norm(states[:, 3:6], axis=1)
mass_kg = states[:, 6]

print("--- РЕЗУЛЬТАТ ПОСАДКИ ---")
print(f"Режим:              {MODE}")
print(f"Время спуска:       {t:.1f} с ({t / 60:.1f} мин)")
print(f"Скорость касания:   {np.linalg.norm(state[3:6]):.2f} м/с")
print(f"Остаток массы:      {state[6]:.1f} кг")

if USE_TARGET:
    miss = np.linalg.norm(state[0:3] - TARGET_POS)
    print(f"Промах от цели:     {miss / 1000:.2f} км")


# =============================================================================
# 6. Загрузка телеметрии KSP и синхронизация
# =============================================================================
t_ksp = h_ksp = v_ksp = m_ksp = T_ksp = None

if MODE == "KSP" and os.path.exists(CSV_PATH):
    data = np.genfromtxt(CSV_PATH, delimiter=",", names=True)

    t_raw = data["t_s"]
    h_raw = data["altitude_m"] / 1000.0
    v_raw = data["v_total_ms"]
    m_raw = data["mass_kg"]
    T_raw = data["thrust_kN"]

    # Ищем момент выхода двигателя на режим: тяга > 50% от максимума в логе
    T_max_log = np.max(T_raw)
    ignition_indices = np.where(T_raw > 0.5 * T_max_log)[0]

    if len(ignition_indices) > 0:
        start_idx = ignition_indices[0]
        # Уточняем момент по высоте: ищем строку, где высота ближе всего к H_START
        lo = max(0, start_idx - 20)
        hi = min(len(t_raw), start_idx + 20)
        candidates = np.arange(lo, hi)
        diffs = np.abs(h_raw[candidates] - H_START / 1000.0)
        start_idx = candidates[np.argmin(diffs)]

        t0 = t_raw[start_idx]
        t_ksp = t_raw[start_idx:] - t0
        h_ksp = h_raw[start_idx:]
        v_ksp = v_raw[start_idx:]
        m_ksp = m_raw[start_idx:]
        T_ksp = T_raw[start_idx:]


# =============================================================================
# 7. Графики
# =============================================================================
fig, axes = plt.subplots(2, 2, figsize=(15, 9))
plt.subplots_adjust(wspace=0.25, hspace=0.3)

# Высота
ax = axes[0, 0]
ax.plot(time_min, altitude_km, "b-", lw=2, label="Модель")
if t_ksp is not None:
    ax.plot(t_ksp / 60.0, h_ksp, "r--", lw=2, label="KSP (CSV)")
ax.set_xlabel("Время, мин"); ax.set_ylabel("Высота, км")
ax.set_title("Профиль высоты")
ax.grid(True, linestyle="--", alpha=0.6); ax.legend()

# Скорость
ax = axes[0, 1]
ax.plot(time_min, speed_ms, "b-", lw=2, label="Модель")
if t_ksp is not None:
    ax.plot(t_ksp / 60.0, v_ksp, "r--", lw=2, label="KSP (CSV)")
ax.set_xlabel("Время, мин"); ax.set_ylabel("Скорость, м/с")
ax.set_title("Скорость аппарата")
ax.grid(True, linestyle="--", alpha=0.6); ax.legend()

# Масса
ax = axes[1, 0]
ax.plot(time_min, mass_kg, "b-", lw=2, label="Модель")
if t_ksp is not None:
    ax.plot(t_ksp / 60.0, m_ksp, "r--", lw=2, label="KSP (CSV)")
ax.set_xlabel("Время, мин"); ax.set_ylabel("Масса, кг")
ax.set_title("Динамика массы")
ax.grid(True, linestyle="--", alpha=0.6); ax.legend()

# Тяга
ax = axes[1, 1]
ax.plot(time_min, thrusts_kn, "b-", lw=2, label="Модель")
if t_ksp is not None:
    ax.plot(t_ksp / 60.0, T_ksp, "r--", lw=2, label="KSP (CSV)")
ax.axhline(T_MAX / 1000.0, color="k", linestyle=":", alpha=0.5, label="Макс. тяга")
ax.axhline(T_MIN / 1000.0, color="k", linestyle=":", alpha=0.5, label="Мин. тяга")
ax.set_xlabel("Время, мин"); ax.set_ylabel("Тяга, кН")
ax.set_title("Работа двигателя")
ax.grid(True, linestyle="--", alpha=0.6); ax.legend()

plt.suptitle(f"Спуск: режим {MODE}", fontsize=16)
plt.show()


# =============================================================================
# 8. Численное сравнение модели с телеметрией KSP
# =============================================================================
if t_ksp is not None:
    t_common_max = min(time_min[-1], t_ksp[-1] / 60.0)
    mask = (t_ksp / 60.0) <= t_common_max

    h_interp = np.interp(t_ksp[mask] / 60.0, time_min, altitude_km)
    v_interp = np.interp(t_ksp[mask] / 60.0, time_min, speed_ms)
    m_interp = np.interp(t_ksp[mask] / 60.0, time_min, mass_kg)
    T_interp = np.interp(t_ksp[mask] / 60.0, time_min, thrusts_kn)

    print("\n=== СРАВНЕНИЕ МОДЕЛИ И KSP ===")
    print(f"Высота:   макс {np.max(np.abs(h_interp - h_ksp[mask])):.3f} км, "
          f"среднее {np.mean(np.abs(h_interp - h_ksp[mask])):.3f} км")
    print(f"Скорость: макс {np.max(np.abs(v_interp - v_ksp[mask])):.2f} м/с, "
          f"среднее {np.mean(np.abs(v_interp - v_ksp[mask])):.2f} м/с")
    print(f"Масса:    макс {np.max(np.abs(m_interp - m_ksp[mask])):.1f} кг, "
          f"среднее {np.mean(np.abs(m_interp - m_ksp[mask])):.1f} кг")
    print(f"Тяга:     макс {np.max(np.abs(T_interp - T_ksp[mask])):.2f} кН, "
          f"среднее {np.mean(np.abs(T_interp - T_ksp[mask])):.2f} кН")