import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA

data = np.load("clean.npz")
X, y = data["X"] / 255.0, data["y"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print("train images:", len(Xtr), " test images:", len(Xte))


def accuracy(train, test):
    return LogisticRegression(max_iter=300).fit(train, ytr).score(test, yte)


print("\nFEATURE SELECTION")
print("all 784 pixels: accuracy %.3f" % accuracy(Xtr, Xte))

vt = VarianceThreshold(0).fit(Xtr)
print("step 1, removed always-zero pixels:", 784 - vt.get_support().sum())
A, B = vt.transform(Xtr), vt.transform(Xte)
print("pixels left:", A.shape[1], " accuracy %.3f" % accuracy(A, B))

kb = SelectKBest(f_classif, k=300).fit(A, ytr)
C, D = kb.transform(A), kb.transform(B)
print("step 2, kept the best 300 pixels, accuracy %.3f" % accuracy(C, D))

kept = np.zeros(784)
kept[np.where(vt.get_support())[0]] = 0.4
kept[np.where(vt.get_support())[0][kb.get_support()]] = 1.0

print("\nDIMENSIONALITY REDUCTION (PCA)")
pca = PCA().fit(C)
cum = np.cumsum(pca.explained_variance_ratio_)
for p in (0.90, 0.95):
    print("components to keep %d%% of the variance: %d" % (p * 100, np.searchsorted(cum, p) + 1))
pca50 = PCA(50).fit(C)
print("50 components keep %.0f%% of the variance" % (100 * cum[49]))
print("accuracy with 300 pixels:     %.3f" % accuracy(C, D))
print("accuracy with 50 components:  %.3f" % accuracy(pca50.transform(C), pca50.transform(D)))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].imshow(kept.reshape(28, 28), cmap="Blues", vmin=0, vmax=1)
ax[0].axis("off")
ax[0].set_title("Dark: 300 Kept, Light: Dropped, White: Always Zero", fontsize=9)
ax[1].plot(np.arange(1, len(cum) + 1), cum, color="#1f6feb")
ax[1].axvline(50, color="#d1242f", linestyle="--")
ax[1].set_title("Variance Kept Against Components")
ax[1].set_xlabel("number of components")
ax[1].set_ylabel("variance kept")
plt.tight_layout()
plt.savefig("figs/selection.png", dpi=200)
