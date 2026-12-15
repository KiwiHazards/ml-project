import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

os.makedirs("figs", exist_ok=True)

try:
    from tensorflow.keras.datasets import mnist
    (xtr, ytr), (xte, yte) = mnist.load_data()
    X = np.concatenate([xtr, xte]).reshape(-1, 784).astype(float)
    y = np.concatenate([ytr, yte])
    idx = np.random.RandomState(42).permutation(len(X))[:10000]
    X, y = X[idx], y[idx]
except ImportError:
    from mlxtend.data import mnist_data
    X, y = mnist_data()
    y = y.astype(int)

n_start = len(X)
print("images:", len(X), " pixels per image:", X.shape[1])

print("\n1. MISSING OR INVALID VALUES")
print("missing values:", int(np.isnan(X).sum()))
print("pixels outside 0-255:", int(((X < 0) | (X > 255)).sum()))
print("labels outside 0-9:", int(((y < 0) | (y > 9)).sum()))

print("\n2. DUPLICATES")
dup = pd.DataFrame(X).duplicated().values
print("duplicate images:", int(dup.sum()))
X, y = X[~dup], y[~dup]


def speckle_count(img):
    blobs, n = ndimage.label(img.reshape(28, 28) > 0, structure=np.ones((3, 3)))
    sizes = ndimage.sum(np.ones_like(blobs), blobs, index=range(1, n + 1))
    return int(sum(s for s in sizes if s <= 3))


def remove_speckles(img):
    img = img.reshape(28, 28).copy()
    blobs, n = ndimage.label(img > 0, structure=np.ones((3, 3)))
    for i in range(1, n + 1):
        if (blobs == i).sum() <= 3:
            img[blobs == i] = 0
    return img.reshape(-1)


print("\n3. NOISE (tiny stray dots)")
print("stray dot pixels before:", sum(speckle_count(im) for im in X))
X = np.array([remove_speckles(im) for im in X])
print("stray dot pixels after:", sum(speckle_count(im) for im in X))

print("\n4. OUTLIERS (amount of ink per image, compared within each digit)")
ink = (X > 0).sum(axis=1)
df = pd.DataFrame({"ink": ink, "label": y})
z = df.groupby("label")["ink"].transform(lambda s: (s - s.mean()) / s.std())
outlier = (z.abs() > 3).values
print("outliers removed:", int(outlier.sum()))
ink_all, outlier_all = ink.copy(), outlier.copy()
X, y = X[~outlier], y[~outlier]

print("\n5. IRRELEVANT PIXELS")
print("pixels that are always 0:", int((X.max(axis=0) == 0).sum()), "of 784")

print("\n6. SCALING")
print("before: min", X.min(), "max", X.max())
Xn = X / 255.0
print("after:  min", Xn.min(), "max", Xn.max())

print("\nimages kept:", len(X), "of", n_start)
np.savez("clean.npz", X=X, y=y)

fig, ax = plt.subplots(1, 4, figsize=(12, 2.7))
ax[0].bar(range(10), np.bincount(y), color="#1f6feb")
ax[0].set_title("Images per Digit")
ax[0].set_xticks(range(10))
ax[1].hist(ink_all[~outlier_all], bins=30, color="#1f6feb", label="kept")
ax[1].hist(ink_all[outlier_all], bins=5, color="#d1242f", label="outliers")
ax[1].set_title("Ink per Image")
ax[1].legend(fontsize=7)
ax[2].hist(X[X > 0], bins=30, color="#9aa5b1")
ax[2].set_title("Pixel Values Before")
ax[3].hist(Xn[Xn > 0], bins=30, color="#1f6feb")
ax[3].set_title("Pixel Values After")
plt.tight_layout()
plt.savefig("figs/cleaning.png", dpi=200)
