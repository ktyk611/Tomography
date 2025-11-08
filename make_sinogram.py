# Sinogram 生成用
import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy import special
import math
from PIL import Image as im
import TOMOGRAPHY_FUNCTION as tf
# from google.colab import files

# 画像書き出し
def img_write(fname, img):
    img = img.astype(np.uint8)
    cv2.imwrite(fname, img)
    return 0

# 画像読み込み
def img_read(fname):
    img = cv2.imread(fname, cv2.IMREAD_GRAYSCALE)
    return img

# 正規化(実数のみ)
def normalize(val):
    f = (val-np.amin(val))/(np.amax(val)-np.amin(val))*255
    return f

# 疑似係数行列による投影（ラドン変換）
def Radon_Cij(Img,Cij_x, Cij_0, Cij_1, Cij_2):
   Y_size, X_size = Img.shape
   num_angles, num_y, num_x = Cij_x.shape
   Sinogram = np.zeros((num_angles, X_size))
   for k in range(num_angles):
      for i in range (Y_size):
         for j in range (X_size):
            x = int(Cij_x[k,i,j])
            if (x>=1 and x<X_size-1):
               # Sinogram.flat[x-1] += Cij_0[k,i,j] * Img[i,j]
               # Sinogram.flat[x] += Cij_1[k,i,j] * Img[i,j]
               # Sinogram.flat[x+1] += Cij_2[k,i,j] * Img[i,j]
               Sinogram[k,x-1] += Cij_0[k,i,j] * Img[i,j]
               Sinogram[k,x] += Cij_1[k,i,j] * Img[i,j]
               Sinogram[k,x+1] += Cij_2[k,i,j] * Img[i,j]
   return Sinogram

# 生成済みの係数行列の読み込み
# 180どまで10step
cij_x = np.load(r"Cij/cij_x_20.npy")
cij_0 = np.load(r"Cij/cij_0_20.npy")
cij_1 = np.load(r"Cij/cij_1_20.npy")
cij_2 = np.load(r"Cij/cij_2_20.npy")

# --- 投影データの作製 (実験データで置き換える) ---
img = img_read("image/fantom512_noise.png")
sinogram = tf.Radon_Cij(img, cij_x, cij_0, cij_1, cij_2)
img_write("image/sinogram_fantom_20.png",normalize(sinogram))
plt.imshow(sinogram,"gray")
plt.show()