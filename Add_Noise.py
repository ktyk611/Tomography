import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy import special
import math
from PIL import Image as im
import TOMOGRAPHY_FUNCTION as tf

img = tf.img_read("image/Tomography_sample.png")

# Generating noise 
mean = 0
sigma = 2e1
noise = np.random.normal(0, sigma, np.shape(img))

# Noise is added to image
image = img + noise
psnr = tf.PSNR(tf.MSE(img,image))
print(f"PSNR:{psnr}")
tf.img_write("image/fantom512_noise.png",tf.normalize(image))
plt.subplot(131,title="Before");plt.imshow(img,"gray")
plt.subplot(132,title="After");plt.imshow(noise,"gray")
plt.subplot(133,title="After");plt.imshow(image,"gray")
plt.show()