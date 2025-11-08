import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy import special
import math
from PIL import Image as im
import TOMOGRAPHY_FUNCTION as tf
# from google.colab import files

# --- 特異値分解による画像再構成 ---

img = tf.img_read("monkey.bmp")

U, S, VT = np.linalg.svd(img)
S = np.diag(S)

reconstructs = [1, 2, 3, 10, 50, 100]

# 画像の再構成
for r in reconstructs:
    X_tilde = U[:,:r] @ S[0:r,:r] @ VT[:r,:]


# 再構成画像の表示
fig, axes = plt.subplots(2, 3, figsize=(12, 6))

for i, r in enumerate(reconstructs):
    X_tilde = U[:,:r] @ S[0:r,:r] @ VT[:r,:]

    ax = axes[i//3, i % 3]
    ax.imshow(X_tilde,"gray")
    ax.set_title(f"reconstruct image(r={r})")

plt.show()


