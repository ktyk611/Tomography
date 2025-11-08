import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy import special
import math
from PIL import Image as im
import TOMOGRAPHY_FUNCTION as tf
from skimage.metrics import structural_similarity

ori = tf.img_read("image/monkey_128.png")

cg = tf.img_read("image/CG_method.png")
cg_rotate = tf.img_read("image/CG_rotate.png")

mse_cg = tf.MSE(ori, cg)
mse_rotate = tf.MSE(ori, cg_rotate)

psnr_cg = tf.PSNR(mse_cg)
psnr_ro = tf.PSNR(mse_rotate)

ssim_cg = structural_similarity(ori, cg, data_range=255)
ssim_ro = structural_similarity(ori, cg_rotate, data_range=255)

print(f"CG_method MSE:{mse_cg}, PSNR:{psnr_cg}, SSIM:{ssim_cg}")
print(f"CG_rotate MSE:{mse_rotate}, PSNR:{psnr_ro}, SSIM:{ssim_cg}")
# plt.subplot(221);plt.plot(mse,label="CG");plt.plot([0,49],[mse_fbp,mse_fbp],label="FBP");plt.ylabel("MSE");plt.xlabel("N (iteration)");plt.legend()
# plt.subplot(222);plt.plot(psnr,label="CG");plt.plot([0,49],[psnr_fbp,psnr_fbp],label="FBP");plt.ylabel("PSNR [dB]");plt.xlabel("N (iteration)");plt.legend()
plt.subplot(131,title="original");plt.imshow(ori,"gray")
plt.subplot(132,title="CG method");plt.imshow(cg,"gray")
plt.subplot(133,title="CG rotate");plt.imshow(cg_rotate,"gray")

plt.show()
