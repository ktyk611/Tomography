import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy import special
import math
from PIL import Image as im
import TOMOGRAPHY_FUNCTION as tf

angle = tf.Projection_Angle(0, 171,20)
x_size = 512
y_size = 512
print(angle)
cij_x, cij_0, cij_1, cij_2 = tf.Make_Cij(y_size, x_size,angle)
np.save(r"Cij/cij_x_20.npy",cij_x)
np.save(r"Cij/cij_0_20.npy",cij_0)
np.save(r"Cij/cij_1_20.npy",cij_1)
np.save(r"Cij/cij_2_20.npy",cij_2)