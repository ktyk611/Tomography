import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy import special
import math
from PIL import Image as im
from scipy import signal
import numba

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

# L (Linear operation)
def Linear_operation(P:np.ndarray, Q:np.ndarray):
    #nppad(p, ((left,right), (ue, shita))) 左右に1ずつパディング，上下はパディングしない
    P_virtual = np.pad(P, ((1, 1), (0, 0)))
    Q_virtual = np.pad(Q, ((0, 0), (1, 1)))
    P_term = P_virtual[1:, :] - P_virtual[:-1, :]
    Q_term = Q_virtual[:, 1:] - Q_virtual[:, :-1]
    L_pq = P_term + Q_term
    return L_pq

# L_Transposition
@numba.jit(nopython=True,cache=True)
def L_Transposition(X:np.ndarray):
    m,n = X.shape
    p, q = np.zeros((m-1,n)), np.zeros((m,n-1))
    p = X[:-1, :] - X[1:, :]
    q = X[:, :-1] - X[:, 1:]
    return p, q

# Pc[] (C = B_l,u : l=0, u=255)
@numba.jit(nopython=True,cache=True)
def Projection_operation(X:np.ndarray):
    l, u = 0.0, 1.0
    X_clip = np.clip(X,l,u)
    return X_clip

# P_p 異方性(Anisotropic)Tvの場合
@numba.jit(nopython=True,cache=True)
def Projection_P_anisotropic(P, Q):
    # Remark 4.2 の P_P1 への射影
    denom_P = np.maximum(1.0, np.abs(P))
    denom_Q = np.maximum(1.0, np.abs(Q))
    return P / denom_P, Q / denom_Q

# p_p 等方性(Isotropic)の場合
# あとでやる

# FGP_Argorith
def FGP_Argorithm(img_noise:np.ndarray, lam:float, N_ite:int):
    b = img_noise
    m,n = b.shape
    t = 1
    p, q = np.zeros((m-1,n)), np.zeros((m,n-1))
    r, s = np.zeros((m-1,n)), np.zeros((m,n-1))
    for k in range (1, N_ite+1):
        L = Linear_operation(r,s)
        Pc = Projection_operation(b - lam*L)
        r_n, s_n = L_Transposition(Pc)
        r_n /=  (8*lam)
        s_n /=  (8*lam)
        p_n, q_n = Projection_P_anisotropic(r_n + r, s_n + s)
        t_n = (1 + np.sqrt(1 + 4*t*t))/2
        r_n = p_n + (t-1)/t_n * (p_n - p)
        s_n = q_n + (t-1)/t_n * (q_n - q)

        #パラメータの更新
        r, s = r_n, s_n
        p, q = p_n, q_n
        t = t_n

    L_p_N = Linear_operation(p, q)
    img_denoised = Projection_operation(b - lam * L_p_N)
    return img_denoised

# Aの代わり(順投影の関数)
# 疑似係数行列による投影（ラドン変換）
@numba.jit(nopython=True,cache=True)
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

# A^Tの代わり (逆投影の関数)
# 疑似係数行列による逆投影
@numba.jit(nopython=True,cache=True)
def Back_Projection_Cij(Sinogram, Cij_x, Cij_0, Cij_1, Cij_2):
   num_angles,Y_size, X_size = Cij_x.shape
   Recon_Img = np.zeros((Y_size, X_size))
   for i in range (Y_size):
      for j in range(X_size):
         sum_val = 0
         for k in range (num_angles):
            x = int(Cij_x[k,i,j])
            if (x>=1 and x<X_size-1):
               sum_val += Sinogram[k,x-1] * Cij_0[k,i,j] + Sinogram[k,x] * Cij_1[k,i,j] + Sinogram[k,x+1] * Cij_2[k,i,j]
         Recon_Img[i,j] = sum_val
   return Recon_Img

# PL(y)の計算
# @numba.jit(nopython=True)
def pL_y_radon(y, b, lam, L, N, Cij_x, Cij_0, Cij_1, Cij_2):
   grad_f_y = 2 * Back_Projection_Cij(Radon_Cij(y, Cij_x, Cij_0, Cij_1, Cij_2) - b, Cij_x, Cij_0, Cij_1, Cij_2)
   Y_denoise = y - (1.0 / L) * grad_f_y
   lam_new = (2.0 * lam) / L
   z = FGP_Argorithm(Y_denoise, lam_new, N)
   return z

# g(x) = 2*lambda*TV(x) のTV項を計算
@numba.jit(nopython=True,cache=True)
def TV_anisotropic(x):
    p, q = L_Transposition(x)
    return np.sum(np.abs(p)) + np.sum(np.abs(q))

# 目的関数 F(x) = f(x) + g(x) の値を計算
@numba.jit(nopython=True,cache=True)
def F_tomography(x, b, lam, Cij_x, Cij_0, Cij_1, Cij_2):
    # f(x) = ||A(x) - b||^2
    Ax_b = Radon_Cij(x, Cij_x, Cij_0, Cij_1, Cij_2) - b
    f_x = np.sum(Ax_b**2)
    # g(x) = 2 * lam * TV(x)
    g_x = 2.0 * lam * TV_anisotropic(x)
    return f_x + g_x

# MFISTA トモグラフィ画像再構成 (最適化版)
def MFISTA_tomography(b:np.ndarray, lam, N_outer, N_inner, Cij_x, Cij_0, Cij_1, Cij_2):
  m, n = b.shape
  L_f = 2000 * m

  x_k = np.zeros((n,n))
  x_prev = np.zeros((n,n))
  y_k = np.zeros((n,n))
  t_k = 1.0

  F_history = [] # 目的関数の履歴
  x_history = []
  # --- 変更点 1: F(x_0) をループ前に計算 ---
  F_x_prev = F_tomography(x_prev, b, lam, Cij_x, Cij_0, Cij_1, Cij_2)

  print(f"Starting MFISTA. F(x_0) = {F_x_prev:.4e}")

  for k in range(1, N_outer + 1):
    z_k = pL_y_radon(y_k, b, lam, L_f, N_inner, Cij_x, Cij_0, Cij_1, Cij_2)

    t_next = (1.0 + np.sqrt(1.0 + 4.0 * t_k**2)) / 2.0

    F_z_k = F_tomography(z_k, b, lam, Cij_x, Cij_0, Cij_1, Cij_2)
    # --- 変更点 2: F_x_prev の再計算を削除 ---
    # F_x_prev = F_tomography(x_prev, b, lam, Cij_x, Cij_0, Cij_1, Cij_2) # <-- この行を削除

    if F_z_k <= F_x_prev:
      x_k = z_k
      F_x_k = F_z_k # F(z_k) の値を F(x_k) として保持
    else:
      x_k = x_prev
      F_x_k = F_x_prev # F(x_prev) の値を F(x_k) として保持

    F_history.append(F_x_k) # F(x_k) の値を記録
    x_history.append(x_k)
    y_next = x_k + (t_k / t_next) * (z_k - x_k) + ((t_k - 1.0) / t_next) * (x_k - x_prev)

    # パラメータ更新
    y_k = y_next
    t_k = t_next
    x_prev = x_k
    F_x_prev = F_x_k # --- 変更点 3: 次のループのために F(x_k) を F_x_prev にコピー ---

    if k % 10 == 0:
      print(f"Iteration {k}/{N_outer}, F(x) = {F_x_k:.4e}")

  return x_k, F_history, x_history

# MSE(Mean Squared Error)差分２乗平均
def MSE(original_image, target_image):
   y_size, x_size = original_image.shape
   N = y_size * x_size
   mean_squared_error = np.sum((original_image - target_image)**2)/N
   return mean_squared_error

# PSNR(Peak Signal to Noise Ratio)
def PSNR(mse):
   psnr = 10*np.log10(255**2 / mse)
   return psnr

# 生成済みの係数行列の読み込み
# 180どまで10step
cij_x = np.load(r"Cij/cij_x_20.npy")
cij_0 = np.load(r"Cij/cij_0_20.npy")
cij_1 = np.load(r"Cij/cij_1_20.npy")
cij_2 = np.load(r"Cij/cij_2_20.npy")

b = img_read(r"image/sinogram_fantom_20.png")
b = b.astype(float) / 255.0
img_ori = img_read(r"image/Tomography_sample.png")
img_noise = img_read(r"image/fantom512_noise.png")

lam1 = 0.01
N_fgp = 20
N_mfista = 100

img_recon1, F, x = MFISTA_tomography(b, lam1, N_mfista, N_fgp, cij_x, cij_0, cij_1, cij_2)

# img_recon2, F = MFISTA_tomography(b, lam1*8/7, N_mfista, N_fgp, cij_x, cij_0, cij_1, cij_2)
# img_recon3, F = MFISTA_tomography(b, lam1*9/8, N_mfista, N_fgp, cij_x, cij_0, cij_1, cij_2)
# img_write("drive/MyDrive/Colab Notebooks/Reconstracted_img.png",normalize(img_recon))
print(f"PSNR:{PSNR(MSE(img_ori, normalize(img_recon1)))}")
# print(f"PSNR:{PSNR(MSE(img_ori, normalize(img_recon2)))}")
# print(f"PSNR:{PSNR(MSE(img_ori, normalize(img_recon3)))}")
psnr = np.zeros(len(x))
psnr_max = 0
max_i = 0
for i in range(len(x)):
  psnr[i] = PSNR(MSE(img_ori, normalize(x[i])))
  if (psnr[i] > psnr_max):
     psnr_max = psnr[i]
     max_i = i

img_write("renon_fantom_psnr_max.png",normalize(x[max_i]))
img_write("renon_fantom.png",normalize(img_recon1))

plt.subplot(231,title="Before");plt.imshow(img_ori,"gray")
plt.subplot(232,title="Before_noise");plt.imshow(img_noise,"gray")
plt.subplot(233,title="After_1");plt.imshow(img_recon1,"gray")
# plt.subplot(223,title="After_2");plt.imshow(img_recon2,"gray")
# plt.subplot(224,title="After_3");plt.imshow(img_recon3,"gray")
plt.subplot(234,title=f"pnsr max:{max_i}");plt.imshow(x[max_i],"gray")
plt.subplot(235);plt.plot(psnr)
plt.subplot(236);plt.plot(F)

plt.suptitle(f"lambda:{lam1}, N_fgp:{N_fgp}, N_mfista:{N_mfista}")
plt.show()