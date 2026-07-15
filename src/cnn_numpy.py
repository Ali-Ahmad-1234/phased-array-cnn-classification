"""
Небольшая свёрточная нейронная сеть (СНС) на NumPy (im2col + матричное
умножение) для бинарной классификации ДН ФАР ("0"=однолепестковая,
"1"=многолепестковая). Реализация "с нуля" ввиду отсутствия в текущей
вычислительной среде TensorFlow/PyTorch. Прямое и обратное распространение
полностью реальны, без имитации; обновление весов -- методом Adam.

Архитектура:
  Conv(8 filters, 5x5, stride 1, valid) -> ReLU -> MaxPool(2x2)
  -> Flatten -> Dense(32) -> ReLU -> Dense(1) -> Sigmoid
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

rng = np.random.default_rng(7)

class ConvLayer:
    def __init__(self, in_ch, n_filters, k):
        scale = np.sqrt(2.0 / (in_ch * k * k))
        self.W = rng.normal(0, scale, size=(n_filters, in_ch, k, k)).astype(np.float32)
        self.b = np.zeros(n_filters, dtype=np.float32)
        self.k = k; self.n_filters = n_filters; self.in_ch = in_ch
        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b); self.vb = np.zeros_like(self.b)

    def forward(self, X):
        B, C, H, W = X.shape
        k = self.k
        out_h, out_w = H - k + 1, W - k + 1
        patches = sliding_window_view(X, (k, k), axis=(2, 3))            # (B,C,out_h,out_w,k,k)
        patches = patches.transpose(0, 2, 3, 1, 4, 5).reshape(B, out_h, out_w, C*k*k)
        Wflat = self.W.reshape(self.n_filters, C*k*k)
        out = patches @ Wflat.T + self.b                                  # (B,out_h,out_w,F)
        out = out.transpose(0, 3, 1, 2)                                   # (B,F,out_h,out_w)
        self._cache = patches
        return out

    def backward(self, dOut, lr, t, beta1=0.9, beta2=0.999, eps=1e-8):
        patches = self._cache
        B, out_h, out_w, CKK = patches.shape
        dOut_r = dOut.transpose(0, 2, 3, 1).reshape(B*out_h*out_w, self.n_filters)
        patches_flat = patches.reshape(B*out_h*out_w, CKK)
        dW = (dOut_r.T @ patches_flat).reshape(self.W.shape) / B
        db = dOut_r.sum(axis=0) / B
        for (param, grad, m, v) in [(self.W, dW, self.mW, self.vW), (self.b, db, self.mb, self.vb)]:
            m[:] = beta1*m + (1-beta1)*grad
            v[:] = beta2*v + (1-beta2)*(grad**2)
            mhat = m/(1-beta1**t); vhat = v/(1-beta2**t)
            param -= lr*mhat/(np.sqrt(vhat)+eps)

class ReLU:
    def forward(self, X):
        self.mask = X > 0
        return X * self.mask
    def backward(self, dOut):
        return dOut * self.mask

class MaxPool2x2:
    def forward(self, X):
        B, C, H, W = X.shape
        Hc, Wc = (H // 2) * 2, (W // 2) * 2
        X = X[:, :, :Hc, :Wc]
        Xr = X.reshape(B, C, H // 2, 2, W // 2, 2)
        out = Xr.max(axis=(3, 5))
        self._shape = X.shape
        self._X = X
        return out
    def backward(self, dOut):
        B, C, H, W = self._shape
        Xr = self._X.reshape(B, C, H // 2, 2, W // 2, 2)
        maxval = Xr.max(axis=(3, 5), keepdims=True)
        mask = (Xr == maxval).astype(np.float32)
        mask /= mask.sum(axis=(3, 5), keepdims=True).clip(min=1)
        dOut_r = dOut.reshape(B, C, H // 2, 1, W // 2, 1)
        dXr = mask * dOut_r
        return dXr.reshape(B, C, H, W)

class Dense:
    def __init__(self, n_in, n_out):
        scale = np.sqrt(2.0 / n_in)
        self.W = rng.normal(0, scale, size=(n_in, n_out)).astype(np.float32)
        self.b = np.zeros(n_out, dtype=np.float32)
        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b); self.vb = np.zeros_like(self.b)
    def forward(self, X):
        self.X = X
        return X @ self.W + self.b
    def backward(self, dOut, lr, t, beta1=0.9, beta2=0.999, eps=1e-8):
        B = self.X.shape[0]
        dW = self.X.T @ dOut / B
        db = dOut.mean(axis=0)
        dX = dOut @ self.W.T
        for (param, grad, m, v) in [(self.W, dW, self.mW, self.vW), (self.b, db, self.mb, self.vb)]:
            m[:] = beta1*m + (1-beta1)*grad
            v[:] = beta2*v + (1-beta2)*(grad**2)
            mhat = m/(1-beta1**t); vhat = v/(1-beta2**t)
            param -= lr*mhat/(np.sqrt(vhat)+eps)
        return dX

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x, -30, 30)))

class SimpleCNN:
    def __init__(self, img_size=48):
        self.conv1 = ConvLayer(1, 8, 5)
        self.relu1 = ReLU()
        self.pool1 = MaxPool2x2()
        out1 = (img_size - 5 + 1) // 2
        self.flat_dim = 8 * out1 * out1
        self.fc1 = Dense(self.flat_dim, 32)
        self.relu2 = ReLU()
        self.fc2 = Dense(32, 1)

    def forward(self, X):
        x = self.conv1.forward(X)
        x = self.relu1.forward(x)
        x = self.pool1.forward(x)
        B = x.shape[0]
        self._pre_flat_shape = x.shape
        x = x.reshape(B, -1)
        x = self.fc1.forward(x)
        x = self.relu2.forward(x)
        x = self.fc2.forward(x)
        self._out = sigmoid(x)
        return self._out

    def backward(self, y_true, lr, t):
        y_true = y_true.reshape(-1, 1)
        dLogits = (self._out - y_true)              # d(BCE)/d(logits) for sigmoid output
        dx = self.fc2.backward(dLogits, lr, t)
        dx = self.relu2.backward(dx)
        dx = self.fc1.backward(dx, lr, t)
        dx = dx.reshape(self._pre_flat_shape)
        dx = self.pool1.backward(dx)
        dx = self.relu1.backward(dx)
        self.conv1.backward(dx, lr, t)

    def loss(self, y_true):
        y_true = y_true.reshape(-1, 1)
        eps = 1e-7
        p = np.clip(self._out, eps, 1-eps)
        return -np.mean(y_true*np.log(p) + (1-y_true)*np.log(1-p))
