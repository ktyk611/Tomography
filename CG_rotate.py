import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy import special
import math
from PIL import Image as im
import TOMOGRAPHY_FUNCTION as tf

# --- 共役勾配法(回転計算) ---
# 共役勾配法（反復法）の繰り返し回数
N = 50

# 生成済みの係数行列の読み込み
# 180どまで60step
cij_x = np.load(r"Cij/cij_x_4.npy")
cij_0 = np.load(r"Cij/cij_0_4.npy")
cij_1 = np.load(r"Cij/cij_1_4.npy")
cij_2 = np.load(r"Cij/cij_2_4.npy")

# --- 投影データの作製 (実験データで置き換える)---
img = tf.img_read("image/pure_phase.png")
sinogram = tf.Radon_Cij(img, cij_x, cij_0, cij_1, cij_2)

# --- ここからが共役勾配法（再構成手法） ---

img_rec = np.zeros((img.shape))
# g, d は再構成画像
g = tf.Back_Projection_Rotate(sinogram, 180)
d = g

rec = np.zeros((50,128,128))
for i in range(N):
   # 反復計算 (逐次近似画像再構成 p119)
   Cd = tf.Radon_rotate(d, 180, 60)
   alp = d.flatten() @ g.flatten() / (Cd.flatten() @ Cd.flatten())
   f_ne = img_rec + alp * d
   g_ne = g - alp * tf.Back_Projection_Rotate(Cd, 180)
   beta = g_ne.flatten() @ g_ne.flatten() / (g.flatten() @ g.flatten())
   d_ne = g_ne + beta * d
   # パラメータの更新
   g = g_ne
   d = d_ne
   img_rec = f_ne
   rec[i] = tf.normalize(img_rec)

#tf.img_write("image/CG_rotate_vortex_phase.png", np.rot90(tf.normalize(rec[49])))
# np.save("rec.npy",rec)

# 再構成画像の表示
plt.subplot(231,title="2");plt.imshow(rec[1],"gray")
plt.subplot(232,title="3");plt.imshow(rec[2],"gray")
plt.subplot(233,title="6");plt.imshow(rec[5],"gray")
plt.subplot(234,title="10");plt.imshow(rec[9],"gray")
plt.subplot(235,title="32");plt.imshow(rec[31],"gray")
plt.subplot(236,title="50");plt.imshow(rec[49],"gray")

plt.show()