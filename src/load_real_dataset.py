"""
Загрузка РЕАЛЬНЫХ изображений диаграмм направленности, сгенерированных
и вручную размеченных автором (папки yes/no, результат работы MATLAB-кода
пользователя). Изображения приводятся к единому размеру и формату для
обучения свёрточной нейронной сети.
"""
import os, time
import numpy as np
from PIL import Image

YES_DIR = "../data/yes"
NO_DIR = "../data/no"
IMG_SIZE = 64

def load_folder(folder, label, limit=None):
    files = sorted(os.listdir(folder))
    if limit:
        files = files[:limit]
    imgs = []
    n_bad = 0
    for fn in files:
        path = os.path.join(folder, fn)
        try:
            im = Image.open(path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            imgs.append(arr)
        except Exception as e:
            n_bad += 1
            continue
    if n_bad:
        print(f"  предупреждение: пропущено {n_bad} повреждённых/нечитаемых файлов из {folder}")
    imgs = np.stack(imgs, axis=0).astype(np.float32)
    labels = np.full(imgs.shape[0], label, dtype=np.float32)
    return imgs, labels

if __name__ == "__main__":
    t0 = time.time()
    imgs_yes, labels_yes = load_folder(YES_DIR, 1)
    print(f"yes: {imgs_yes.shape[0]} загружено за {time.time()-t0:.1f} с")
    t1 = time.time()
    imgs_no, labels_no = load_folder(NO_DIR, 0)
    print(f"no: {imgs_no.shape[0]} загружено за {time.time()-t1:.1f} с")

    imgs = np.concatenate([imgs_yes, imgs_no], axis=0)
    labels = np.concatenate([labels_yes, labels_no], axis=0)

    # инвертируем так, чтобы линия ДН (тёмная на белом фоне) имела высокое значение
    imgs = 1.0 - imgs

    np.savez_compressed("real_dataset_64.npz", images=imgs, labels=labels)
    print("Итого:", imgs.shape, "  yes:", int(labels.sum()), " no:", int((1-labels).sum()))
