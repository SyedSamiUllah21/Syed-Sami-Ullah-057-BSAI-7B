# %% [markdown]
# # Week 8 - Task D1: PCA by hand on five patients
#
# `data/pca_five.csv` is five patients and two measurements, chosen so every number comes out exact. I do the ten steps with plain arithmetic first (each step written out, and the code only does the sums I'd do on paper, no `PCA()`), then check the answer against `edalib.pca_fit()` and `sklearn`.
#
# | patient | bmi | sbp_mmhg |
# |---|---|---|
# | PH-00001 | 24 | 118 |
# | PH-00002 | 26 | 126 |
# | PH-00003 | 28 | 122 |
# | PH-00004 | 30 | 130 |
# | PH-00005 | 32 | 134 |

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    HERE = Path(__file__).resolve().parent
except NameError:                               # notebook: opened from week8/ or from week8/submission/
    HERE = Path.cwd() / "submission" if (Path.cwd() / "submission").exists() else Path.cwd()


def find_root(start):
    for cand in (start.parent, start, start.parent / "assignments", start / "assignments"):
        if (cand / "data" / "pca_five.csv").exists() and (cand / "edalib.py").exists():
            return cand
    raise SystemExit("Can't find data/ and the toolkits. Put this folder next to them (see README).")


ROOT = find_root(HERE)
sys.path.insert(0, str(ROOT))
import edalib as el

five = pd.read_csv(ROOT / "data" / "pca_five.csv")
bmi = five.bmi.to_list()
sbp = five.sbp_mmhg.to_list()
n = len(bmi)
five

# %% [markdown]
# ## Means and standard deviations (`ddof = 1`)
#
# - `bmi`: mean = (24 + 26 + 28 + 30 + 32) / 5 = 140 / 5 = **28**. Deviations -4, -2, 0, 2, 4; squares 16 + 4 + 0 + 4 + 16 = 40; variance = 40 / 4 = 10; sd = **√10 = 3.162278**.
# - `sbp_mmhg`: mean = (118 + 126 + 122 + 130 + 134) / 5 = 630 / 5 = **126**. Deviations -8, 0, -4, 4, 8; squares 64 + 0 + 16 + 16 + 64 = 160; variance = 160 / 4 = 40; sd = **√40 = 6.324555**.

# %%
m_b, m_s = sum(bmi) / n, sum(sbp) / n
dev_b, dev_s = [x - m_b for x in bmi], [x - m_s for x in sbp]
var_b, var_s = sum(d * d for d in dev_b) / (n - 1), sum(d * d for d in dev_s) / (n - 1)
sd_b, sd_s = var_b ** 0.5, var_s ** 0.5
print(f"bmi: mean {m_b}, deviations {dev_b}, variance {var_b}, sd {sd_b:.6f}")
print(f"sbp: mean {m_s}, deviations {dev_s}, variance {var_s}, sd {sd_s:.6f}")
assert (m_b, m_s, var_b, var_s) == (28, 126, 10, 40)

# %% [markdown]
# ## Steps 1-2 · Centre and scale: z = (x - mean) / sd
#
# - `z(bmi)` = (-4, -2, 0, 2, 4) / √10. Since 2/√10 = 0.632456 and 4/√10 = 1.264911: **-1.26491, -0.63246, 0, +0.63246, +1.26491**.
# - `z(sbp)` = (-8, 0, -4, 4, 8) / √40 = (-4, 0, -2, 2, 4) / √10: **-1.26491, 0, -0.63246, +0.63246, +1.26491**.
#
# Same numbers, different order: the two columns are the same five values on the same scale once standardised, just matched to different patients.

# %%
zb = [d / sd_b for d in dev_b]
zs = [d / sd_s for d in dev_s]
print("z(bmi):", [round(float(v), 5) for v in zb])
print("z(sbp):", [round(float(v), 5) for v in zs])
assert np.allclose(zb, [-1.26491, -0.63246, 0, 0.63246, 1.26491], atol=1e-5)
assert np.allclose(zs, [-1.26491, 0, -0.63246, 0.63246, 1.26491], atol=1e-5)

# %% [markdown]
# ## Step 3 · The covariance matrix S of the standardised columns
#
# Each z column has variance 1 by construction, so the diagonal is 1. The off-diagonal is the sum of the products divided by n - 1:
#
# products z(bmi)·z(sbp) = (-4)(-4)/10, (-2)(0)/10, (0)(-2)/10, (2)(2)/10, (4)(4)/10 = 1.6, 0, 0, 0.4, 1.6. Sum = 3.6, divided by 4 = **0.9**.
#
# **S = [[1.0, 0.9], [0.9, 1.0]]**, exactly.

# %%
s11 = sum(a * a for a in zb) / (n - 1)
s22 = sum(b * b for b in zs) / (n - 1)
s12 = sum(a * b for a, b in zip(zb, zs)) / (n - 1)
S = np.array([[s11, s12], [s12, s22]])
print("products:", [round(a * b, 4) for a, b in zip(zb, zs)], " sum", round(sum(a * b for a, b in zip(zb, zs)), 4))
print("S =", S.round(10).tolist())
assert np.allclose(S, [[1, 0.9], [0.9, 1]], atol=1e-12)

# %% [markdown]
# ## Steps 4-6 · The eigenvalues
#
# Solve det(S - λI) = 0:
#
# (1 - λ)² - 0.9² = 0 → (1 - λ)² = 0.81 → 1 - λ = ±0.9 → **λ₁ = 1.9, λ₂ = 0.1**.
#
# Check: λ₁ + λ₂ = 2 = trace(S), and λ₁ · λ₂ = 0.19 = det(S) = 1 - 0.81.

# %%
a, b, c = 1.0, -(S[0, 0] + S[1, 1]), S[0, 0] * S[1, 1] - S[0, 1] ** 2      # λ² - trace·λ + det = 0
disc = (b * b - 4 * a * c) ** 0.5
lam1, lam2 = (-b + disc) / 2, (-b - disc) / 2
print(f"lambda^2 {b:+.1f} lambda {c:+.2f} = 0  ->  lambda1 = {lam1:.6f}, lambda2 = {lam2:.6f}")
assert np.isclose(lam1, 1.9) and np.isclose(lam2, 0.1)

# %% [markdown]
# ## Step 7 · The eigenvectors
#
# For λ₁ = 1.9: (S - 1.9I)w = 0 gives -0.9 w₁ + 0.9 w₂ = 0, so w₁ = w₂. Unit length: w = (1/√2, 1/√2) = **(0.707107, 0.707107)**.
#
# For λ₂ = 0.1: (S - 0.1I)w = 0 gives 0.9 w₁ + 0.9 w₂ = 0, so w₂ = -w₁: **(-0.707107, 0.707107)**.
#
# Either could be multiplied by -1 and still be the same axis.

# %%
r2 = 1 / 2 ** 0.5
w1, w2 = np.array([r2, r2]), np.array([-r2, r2])
for lam, w in ((lam1, w1), (lam2, w2)):
    print(f"S @ w = {np.round(S @ w, 6).tolist()}  =  {lam:.1f} * w = {np.round(lam * w, 6).tolist()}")
    assert np.allclose(S @ w, lam * w)

# %% [markdown]
# ## Step 8 · Perpendicular?
#
# w₁ · w₂ = (0.707107)(-0.707107) + (0.707107)(0.707107) = -0.5 + 0.5 = **0**.
#
# It had to be: S is symmetric, and the eigenvectors of a symmetric matrix that belong to different eigenvalues are always orthogonal. (Proof in one line: λ₁ w₁·w₂ = (Sw₁)·w₂ = w₁·(Sw₂) = λ₂ w₁·w₂, and λ₁ ≠ λ₂, so w₁·w₂ = 0.) That's why PCA's components never share information.

# %%
print("w1 . w2 =", float(w1 @ w2))
assert abs(w1 @ w2) < 1e-15

# %% [markdown]
# ## Step 9 · The scores
#
# PC1 = 0.707107 · z(bmi) + 0.707107 · z(sbp). Written out:
#
# | patient | z(bmi) | z(sbp) | PC1 = (zb + zs)/√2 | PC2 = (-zb + zs)/√2 |
# |---|---|---|---|---|
# | 1 | -1.26491 | -1.26491 | **-1.78885** | **0** |
# | 2 | -0.63246 | 0 | **-0.44721** | **+0.44721** |
# | 3 | 0 | -0.63246 | **-0.44721** | **-0.44721** |
# | 4 | +0.63246 | +0.63246 | **+0.89443** | **0** |
# | 5 | +1.26491 | +1.26491 | **+1.78885** | **0** |

# %%
pc1 = [w1[0] * a + w1[1] * b for a, b in zip(zb, zs)]
pc2 = [w2[0] * a + w2[1] * b for a, b in zip(zb, zs)]
print("PC1:", [round(float(v), 5) for v in pc1])
print("PC2:", [round(float(v), 5) + 0.0 for v in pc2])
assert np.allclose(pc1, [-1.78885, -0.44721, -0.44721, 0.89443, 1.78885], atol=1e-5)
assert np.allclose(pc2, [0, 0.44721, -0.44721, 0, 0], atol=1e-5)

# %% [markdown]
# ## Step 10 · Explained variance ratio
#
# λ₁ / (λ₁ + λ₂) = 1.9 / 2 = **0.95**, and λ₂ / 2 = **0.05**.
#
# **Check:** the variance of the PC1 scores is (1.78885² + 0.44721² + 0.44721² + 0.89443² + 1.78885²) / 4 = (3.2 + 0.2 + 0.2 + 0.8 + 3.2) / 4 = 7.6 / 4 = **1.9**. PC2: (0.2 + 0.2) / 4 = **0.1**. The eigenvalues are the variances of the scores.

# %%
evr = [lam1 / (lam1 + lam2), lam2 / (lam1 + lam2)]
v1 = sum(p * p for p in pc1) / (n - 1)
v2 = sum(p * p for p in pc2) / (n - 1)
print(f"explained variance ratio {evr[0]:.4f}, {evr[1]:.4f};  var(PC1) = {v1:.6f}, var(PC2) = {v2:.6f}")
assert np.allclose(evr, [0.95, 0.05]) and np.isclose(v1, 1.9) and np.isclose(v2, 0.1)

# %% [markdown]
# ## The same thing, three ways
#
# My hand version, `edalib.pca_fit()` and `sklearn.decomposition.PCA` on the standardised columns. The signs of a component are arbitrary, so I compare the absolute loadings and the scores up to sign.

# %%
X = five[["bmi", "sbp_mmhg"]].to_numpy(float)
scores, comp, evr_el, _, _ = el.pca_fit(X, standardise=True)
from sklearn.decomposition import PCA

Z = (X - X.mean(0)) / X.std(0, ddof=1)
sk = PCA().fit(Z)
sk_scores = sk.transform(Z)
tab = pd.DataFrame({"by hand": [evr[0], evr[1], abs(w1[0]), abs(w2[0])],
                    "edalib.pca_fit": [evr_el[0], evr_el[1], abs(comp[0, 0]), abs(comp[1, 0])],
                    "sklearn PCA": [sk.explained_variance_ratio_[0], sk.explained_variance_ratio_[1],
                                    abs(sk.components_[0, 0]), abs(sk.components_[1, 0])]},
                   index=["EVR PC1", "EVR PC2", "|w1[bmi]|", "|w2[bmi]|"])
for other in (scores, sk_scores):
    for k, mine in enumerate((pc1, pc2)):
        sign = np.sign(other[np.argmax(np.abs(other[:, k])), k]) * np.sign(mine[int(np.argmax(np.abs(mine)))])
        assert np.allclose(other[:, k] * sign, mine, atol=1e-9)
assert np.allclose(tab["by hand"], tab["edalib.pca_fit"], atol=1e-9) and np.allclose(tab["by hand"], tab["sklearn PCA"], atol=1e-9)
print("all three agree to 1e-9 (scores up to sign)")
tab.round(6)

# %% [markdown]
# ## The two sentences
#
# **Why λ₁ + λ₂ = 2, the number of columns.** The eigenvalues add up to the trace of S, which is the total variance; after standardising, each column has variance exactly 1, so two columns give a total of 2. PCA only redistributes that total between the components (1.9 + 0.1), it never creates or loses any.
#
# **Why S came out as the correlation matrix.** The covariance of two standardised columns *is* their correlation, so S equals the correlation matrix whenever the columns are standardised first (and only then, unless every column already has sd 1). Had I skipped step 2, S would have been the raw covariance matrix [[10, 18], [18, 40]], whose eigenvalues are about 48.4 and 1.6: PC1 would claim 96.9% and lean towards `sbp_mmhg` (loadings about 0.42, 0.91) just because mmHg varies more than kg/m². Same patients, a different answer, decided by the units.

# %%
raw_cov = np.cov(X, rowvar=False)
vals, vecs = np.linalg.eigh(raw_cov)
print("raw covariance:", raw_cov.tolist())
print(f"eigenvalues {vals[::-1].round(3).tolist()}, PC1 share {vals[-1] / vals.sum():.3f}, PC1 loadings {np.abs(vecs[:, -1]).round(2).tolist()}")
assert np.allclose(raw_cov, [[10, 18], [18, 40]])
