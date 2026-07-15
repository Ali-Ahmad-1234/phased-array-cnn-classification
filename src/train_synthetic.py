import numpy as np
import json, time
from cnn_numpy import SimpleCNN

d = np.load("dataset.npz")
imgs, labels = d["images"], d["labels"].astype(np.float32)
n = imgs.shape[0]
rng = np.random.default_rng(0)
perm = rng.permutation(n)
imgs, labels = imgs[perm], labels[perm]

n_test = int(0.2 * n)
X_test, y_test = imgs[:n_test], labels[:n_test]
X_train, y_train = imgs[n_test:], labels[n_test:]

X_train = X_train[:, None, :, :]  # add channel dim
X_test = X_test[:, None, :, :]

print(f"Train: {X_train.shape[0]}  Test: {X_test.shape[0]}")

net = SimpleCNN(img_size=imgs.shape[1])

epochs = 18
batch_size = 64
lr = 1e-3
history = {"epoch": [], "train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}

t_global = 0
n_train = X_train.shape[0]
t0 = time.time()
for epoch in range(1, epochs+1):
    idx = rng.permutation(n_train)
    Xs, ys = X_train[idx], y_train[idx]
    ep_losses = []
    ep_correct = 0
    for start in range(0, n_train, batch_size):
        xb = Xs[start:start+batch_size]
        yb = ys[start:start+batch_size]
        out = net.forward(xb)
        loss = net.loss(yb)
        t_global += 1
        net.backward(yb, lr, t_global)
        ep_losses.append(loss)
        ep_correct += ((out.flatten() > 0.5).astype(np.float32) == yb).sum()
    train_loss = float(np.mean(ep_losses))
    train_acc = float(ep_correct / n_train)

    # оценка на тесте
    out_test = net.forward(X_test)
    test_loss = float(net.loss(y_test))
    test_pred = (out_test.flatten() > 0.5).astype(np.float32)
    test_acc = float((test_pred == y_test).mean())

    history["epoch"].append(epoch)
    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["test_loss"].append(test_loss)
    history["test_acc"].append(test_acc)
    print(f"Epoch {epoch:2d}/{epochs}  train_loss={train_loss:.4f} train_acc={train_acc:.4f}  test_loss={test_loss:.4f} test_acc={test_acc:.4f}")

elapsed = time.time() - t0
print(f"Training time: {elapsed:.1f} s")

# финальные метрики на тесте
out_test = net.forward(X_test)
pred = (out_test.flatten() > 0.5).astype(int)
y_true = y_test.astype(int)

tp = int(((pred==1)&(y_true==1)).sum())
tn = int(((pred==0)&(y_true==0)).sum())
fp = int(((pred==1)&(y_true==0)).sum())
fn = int(((pred==0)&(y_true==1)).sum())
acc = (tp+tn)/(tp+tn+fp+fn)
precision = tp/(tp+fp) if (tp+fp)>0 else 0.0
recall = tp/(tp+fn) if (tp+fn)>0 else 0.0
f1 = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0.0

metrics = {
    "confusion_matrix": {"TP": tp, "TN": tn, "FP": fp, "FN": fn},
    "accuracy": acc, "precision": precision, "recall": recall, "f1": f1,
    "n_train": int(n_train), "n_test": int(n_test),
    "elapsed_sec": elapsed
}
print(json.dumps(metrics, indent=2, ensure_ascii=False))

with open("history.json","w") as f:
    json.dump(history, f, ensure_ascii=False, indent=2)
with open("metrics.json","w") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)
