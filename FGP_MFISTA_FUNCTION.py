import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy import special
import math
from PIL import Image as im
from scipy import signal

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
    # nppad(p, ((left,right), (ue, shita))) 左右に1ずつパディング，上下はパディングしない 
    P_virtual = np.pad(P, ((1, 1), (0, 0)))
    Q_virtual = np.pad(Q, ((0, 0), (1, 1)))
    P_term = P_virtual[1:, :] - P_virtual[:-1, :]
    Q_term = Q_virtual[:, 1:] - Q_virtual[:, :-1]
    L_pq = P_term + Q_term
    return L_pq

# L_Transposition
def L_Transposition(X:np.ndarray):
    m,n = X.shape
    p, q = np.zeros((m-1,n)), np.zeros((m,n-1))
    p = X[:-1, :] - X[1:, :]
    q = X[:, :-1] - X[:, 1:]
    return p, q

# Pc[] (C = B_l,u : l=0, u=255)
def Projection_operation(X:np.ndarray):
    l, u = 0, 255
    X_clip = np.clip(X,l,u)
    return X_clip

# P_p 異方性(Anisotropic)Tvの場合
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


# 以下，ブラー，デブラーリングをするための関数
# ガウシアンブラー (sigma:標準偏差)
def Gaussian_blur_kernel(size, sigma):
    ax = np.linspace(-(size - 1) / 2., (size - 1) / 2., size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-0.5 * (np.square(xx) + np.square(yy)) / np.square(sigma))
    return kernel / np.sum(kernel)

# ブラー演算子A
def A_blur(X, Blur_kernel):
    return signal.convolve2d(X, Blur_kernel, mode='same', boundary='wrap')

# Aの転置
def A_transpose(X, Blur_kernel):
    flipped_kernel = np.flipud(np.fliplr(Blur_kernel))
    return signal.convolve2d(X, flipped_kernel, mode='same', boundary='wrap')

# pL(y)
def pL_y(y, b, blur_kernel,lam_deblur, L, N_inner):
    grad_f_y = 2.0 * A_transpose( A_blur(y,blur_kernel) - b ,blur_kernel)
    Y_denoise = y - (1.0 / L) * grad_f_y
    lam_new = (2.0 * lam_deblur) / L
    z = FGP_Argorithm(Y_denoise, lam_new, N_inner)
    return z

# g(x) = 2*lambda*TV(x) のTV項を計算
def TV_anisotropic(x):
    p, q = L_Transposition(x)
    return np.sum(np.abs(p)) + np.sum(np.abs(q))

# 目的関数 F(x) = f(x) + g(x) の値を計算
def F_blur(x, b, kernel, lam):
    # f(x) = ||A(x) - b||^2
    Ax_b = A_blur(x, kernel) - b
    f_x = np.sum(Ax_b**2)
    # g(x) = 2 * lam * TV(x)
    g_x = 2.0 * lam * TV_anisotropic(x)
    return f_x + g_x

# MFISTA デブラーリング
def MFISTA_deblurring(b:np.ndarray, kernel, lam, N_outer, N_inner):
    m, n = b.shape
    eigs = np.abs(np.fft.fft2(kernel, (m, n)))**2
    L_f = 2.0 * np.max(eigs)
    
    x_k = b.copy()
    x_prev = b.copy()
    y_k = b.copy()
    t_k = 1.0
    
    F_history = [] # 目的関数の履歴
    
    for k in range(1, N_outer + 1):    
        z_k = pL_y(y_k, b, kernel,lam, L_f, N_inner)
        
        t_next = (1.0 + np.sqrt(1.0 + 4.0 * t_k**2)) / 2.0
        
        F_z_k = F_blur(z_k, b, kernel, lam)
        F_x_prev = F_blur(x_prev, b, kernel, lam)
        
        if F_z_k <= F_x_prev:
            x_k = z_k
        else:
            x_k = x_prev
        # x_k の値を記録
        F_history.append(F_blur(x_k, b, kernel, lam))
        
        y_next = x_k + (t_k / t_next) * (z_k - x_k) + ((t_k - 1.0) / t_next) * (x_k - x_prev)

        # パラメータ更新
        y_k = y_next
        t_k = t_next
        x_prev = x_k

    return x_k, F_history

b = img_read("image/cat_256_blur.png")
kernel = Gaussian_blur_kernel(9, 2.05)
lam = 0.001
N_fgp = 20
N_mfista = 150

img_deblur_denoise, F = MFISTA_deblurring(b, kernel, lam, N_fgp, N_mfista)

plt.subplot(121,title="Before");plt.imshow(b,"gray")
plt.subplot(122,title="After");plt.imshow(img_deblur_denoise,"gray")
plt.show()
