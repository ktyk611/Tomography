import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy import special
import math
from PIL import Image as im
import TOMOGRAPHY_FUNCTION as tf

# 生成済みの係数行列の読み込み
# 180どまで60step
cij_x = np.load(r"Cij/cij_x_6.npy")
cij_0 = np.load(r"Cij/cij_0_6.npy")
cij_1 = np.load(r"Cij/cij_1_6.npy")
cij_2 = np.load(r"Cij/cij_2_6.npy")

# --- 投影データの作製 (実験データで置き換える)---
img = tf.img_read("image/monkey_128.png")
sinogram = tf.Radon_Cij(img, cij_x, cij_0, cij_1, cij_2)
recon_img = tf.Back_Projection_Cij(sinogram, cij_x, cij_0, cij_1, cij_2)
print(sinogram.shape)
# フィルタリング
filtered_sinogram = tf.Filtering_Sinogram(sinogram)
recon_img_filter = tf.Back_Projection_Cij(np.abs(filtered_sinogram), cij_x, cij_0, cij_1, cij_2)
tf.img_write("image/FBP_recon.png",tf.normalize(recon_img_filter))
plt.subplot(221);plt.imshow(sinogram,"gray")
plt.subplot(222);plt.imshow(recon_img,"gray")

plt.subplot(223);plt.imshow(np.abs(filtered_sinogram),"gray")
plt.subplot(224);plt.imshow(recon_img_filter,"gray")
plt.show()