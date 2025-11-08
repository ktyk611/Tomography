import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy import signal
import math
from PIL import Image as im
import TOMOGRAPHY_FUNCTION as tf

def create_gaussian_kernel(size, sigma):
    ax = np.linspace(-(size - 1) / 2., (size - 1) / 2., size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-0.5 * (np.square(xx) + np.square(yy)) / np.square(sigma))
    return kernel / np.sum(kernel)

def A(x, kernel):
    return signal.convolve2d(x, kernel, mode='same', boundary='wrap')


img = tf.img_read("image/cat_256.png")

blur_kernel = create_gaussian_kernel(9,2)
img_blurred = A(img, blur_kernel)

tf.img_write("image/cat_256_blur.png",img_blurred)
plt.subplot(121,title="Before");plt.imshow(img,"gray")
plt.subplot(122,title="After");plt.imshow(img_blurred,"gray")
plt.show()
