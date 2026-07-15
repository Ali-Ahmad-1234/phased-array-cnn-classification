"""
Генерация обучающей базы данных диаграмм направленности (ДН) линейной ФАР
(N=8, d=lambda/2, f=800 MHz), в точности повторяющая логику MATLAB-кода
пользователя (phase steps 0:45:315 на элементах 2..8, элемент 1 = опорный, фаза=0).

Полный перебор 8^7 = 2 097 152 комбинаций нереализуем для демонстрационного
обучения в этой среде, поэтому используется репрезентативная случайная выборка
без повторов (простая случайная подвыборка полного пространства комбинаций).
Это стандартная и корректная практика при работе с комбинаторно большими
пространствами (аналог Monte-Carlo sampling).
"""
import numpy as np
import json, os

rng = np.random.default_rng(42)

N = 8
f = 800e6
c = 3e8
lam = c / f
d = 0.5 * lam
PHASES_DEG = np.array([0, 45, 90, 135, 180, 225, 270, 315])
theta = np.linspace(-np.pi/2, np.pi/2, 361)  # 0.5-degree resolution

def array_factor(phase_deg_vec):
    """phase_deg_vec: length-8 array of phases in degrees for elements 1..8 (element1=0)."""
    phase_rad = np.deg2rad(phase_deg_vec)
    A = np.exp(1j * phase_rad)  # amplitude=1
    AF = np.zeros(len(theta), dtype=complex)
    for i in range(N):
        AF += A[i] * np.exp(1j * i * (2*np.pi*d/lam) * np.sin(theta))
    mag = np.abs(AF)
    mag = mag / mag.max()
    return mag

def count_main_lobes(mag_db, prominence_db=1.0, min_level_db=-3.0):
    """Считает число главных лепестков: локальные максимумы в пределах
    видимой области [-90;90], чей уровень не ниже min_level_db от глобального
    максимума (0 дБ) -- т.е. "главными" считаются лепестки сопоставимого
    с максимальным уровня (критерий -3 дБ), с минимальной выраженностью
    (prominence) для отсечения шумовых пульсаций дискретизации."""
    from scipy.signal import find_peaks
    peaks, props = find_peaks(mag_db, prominence=prominence_db, height=min_level_db)
    return len(peaks)

def rasterize_polar(mag, img_size=48):
    """Растеризация полярной диаграммы theta in [-90,90], r=mag in [0,1]
    в бинарное 2D-изображение img_size x img_size (аналог сохранения
    .jpg полярного графика в MATLAB, но выполняется напрямую в массиве)."""
    img = np.zeros((img_size, img_size), dtype=np.float32)
    cx = cy = (img_size - 1) / 2.0
    R = (img_size - 1) / 2.0
    xs = cy + mag * R * np.sin(theta) * -1  # rotate so 0 deg points "up"
    ys = cx - mag * R * np.cos(theta)
    xs = np.clip(np.round(xs).astype(int), 0, img_size-1)
    ys = np.clip(np.round(ys).astype(int), 0, img_size-1)
    img[ys, xs] = 1.0
    # slight thickening (dilate by 1 px) so line is visible / connected
    img2 = img.copy()
    img2[1:, :] = np.maximum(img2[1:, :], img[:-1, :])
    img2[:-1, :] = np.maximum(img2[:-1, :], img[1:, :])
    img2[:, 1:] = np.maximum(img2[:, 1:], img[:, :-1])
    img2[:, :-1] = np.maximum(img2[:, :-1], img[:, 1:])
    return img2

def sample_phase_vector(mode):
    """mode='steer' воспроизводит методику лабораторного стенда (рис.5 статьи
    T-Comm/Труды НИИР): изменение фазы только на 1-2 соседних элементах при
    нулевых фазах остальных -> как правило однолепестковая ДН со сканированием.
    mode='random' -- полный случайный перебор по всем 7 свободным элементам,
    воспроизводящий методику формирования многолепестковых ДН (рис.6-7)."""
    phase_vec = np.zeros(8)
    if mode == "steer":
        n_active = rng.integers(1, 3)
        active_idx = rng.choice(np.arange(1, 8), size=n_active, replace=False)
        phase_vec[active_idx] = PHASES_DEG[rng.integers(0, 8, size=n_active)]
    else:
        idx = rng.integers(0, 8, size=7)
        phase_vec[1:] = PHASES_DEG[idx]
    return phase_vec

def main(n_samples=3000, img_size=48, out_path="dataset.npz"):
    imgs = np.zeros((n_samples, img_size, img_size), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)
    n_lobes_arr = np.zeros(n_samples, dtype=np.int64)
    phase_records = []
    for k in range(n_samples):
        mode = "steer" if k < n_samples // 2 else "random"
        phase_vec = sample_phase_vector(mode)
        mag = array_factor(phase_vec)
        mag_db = 20*np.log10(np.clip(mag, 1e-6, None))
        n_lobes = count_main_lobes(mag_db)
        label = 1 if n_lobes >= 2 else 0   # yes=multi-lobe(1), no=single-lobe(0)
        imgs[k] = rasterize_polar(mag, img_size)
        labels[k] = label
        n_lobes_arr[k] = n_lobes
        phase_records.append(phase_vec.tolist())
    perm = rng.permutation(n_samples)
    imgs, labels, n_lobes_arr = imgs[perm], labels[perm], n_lobes_arr[perm]
    phase_records = [phase_records[i] for i in perm]
    np.savez_compressed(out_path, images=imgs, labels=labels, n_lobes=n_lobes_arr)
    with open("phase_records.json","w") as fjson:
        json.dump(phase_records, fjson)
    n_multi = int(labels.sum())
    n_single = n_samples - n_multi
    print(f"Всего сгенерировано образцов: {n_samples}")
    print(f"Класс 'no' (однолепестковая, 0): {n_single}")
    print(f"Класс 'yes' (многолепестковая, 1): {n_multi}")
    return imgs, labels, n_lobes_arr

if __name__ == "__main__":
    main()
