import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy import special
import math
from PIL import Image as im
# from google.colab import files

# --- 画像回転によるBPまたはFPB ---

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

# 投影データ(Sinogram)の作成
def Tomography_Scan(img, scan_stop, sacn_step):
  y_size, x_size = img.shape
  center = (int(y_size/2),int(x_size/2))
  scan_start = 0
  angle = np.linspace(scan_start, scan_stop, sacn_step)
  scale = 1
  sinogram = np.zeros((sacn_step, y_size))
  for i in range(sacn_step):
    # 回転させる（画像と東映の回転の向きは逆）
    retval= cv2.getRotationMatrix2D(center, -angle[i], scale)
    im_rotate = cv2.warpAffine(img,retval,(x_size,y_size))
    # 水平方向に投影(走査)
    for j in range(y_size):
      for k in range(x_size):
        sinogram[i,j] += im_rotate[j,k]
  return sinogram

# Sinogram からの再構成
def Back_Projection(sinogram, scan_stop):
  scan_step, x_size = sinogram.shape
  recon_img = np.zeros((x_size, x_size))
  angle = np.linspace(0, scan_stop, scan_step)
  center = (int(x_size/2),int(x_size/2))
  scale = 1

  for i in range(scan_step):
    # dataの引き延ばし
    data_2d = np.tile(sinogram[i], (x_size, 1))
    # 重ね合わせるときの角度を設定（向き合わせのための-90度）
    retval= cv2.getRotationMatrix2D(center, angle[i]-90, scale)
    data_rotate = cv2.warpAffine(data_2d,retval,(x_size, x_size))
    # 重ね合わせ
    recon_img += data_rotate

  return recon_img

# Sinogram を周波数空間でのフィルタリング
def Filtering_Sinogram(sinogram):
  scan_step, x_size = sinogram.shape

  # 周波数空間でのフィルタ生成
  filter = np.zeros(x_size)
  for i in range(x_size):
    filter[i] = np.abs(i - x_size/2)

  # 周波数空間でのフィルタリング
  filtered = np.zeros((scan_step,x_size))
  for i in range(scan_step):
    sinogram_fft = np.fft.fft(sinogram[i], x_size)
    sinogram_fft_shift = np.fft.fftshift(sinogram_fft)

    filtered_fft = filter * sinogram_fft_shift
    filtered[i] = np.fft.ifft(np.fft.fftshift(filtered_fft), x_size)

  return filtered

stop = 150
step = 6

img = img_read("image/pure_phase.png")

sinogram = Tomography_Scan(img, stop, step)
filtered = Filtering_Sinogram(sinogram)

recon = Back_Projection(sinogram, stop)
recon_filter = Back_Projection(filtered, stop)

# img_write("sinogram.png",normalize(sinogram))
# img_write("sinogram_filtered.png",normalize(filtered))
# img_write("Recon.png",normalize(recon))
# img_write("Recon_filter.png",normalize(recon_filter))

# files.download("Recon_vortex.png")
# files.download("Recon_filter_vortex.png")

plt.subplot(221);plt.imshow(sinogram,"gray")
plt.subplot(222);plt.imshow(filtered,"gray")
plt.subplot(223);plt.imshow(recon,"gray")
plt.subplot(224);plt.imshow(recon_filter,"gray")
plt.show()