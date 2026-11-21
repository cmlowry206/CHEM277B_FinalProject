
from pathlib import Path
import numpy as np
import nibabel as nib
import tensorflow as tf
from tensorflow.keras.layers import Input, Activation, BatchNormalization, Conv2D, Conv2DTranspose, MaxPooling2D, concatenate
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K
from data_prep import *

SIZE = (256, 256)

'''
This is from Markus' Unet architecture.ipynb with the only modification
being that the filters go from 16->256 instead of 64->1024
This is to improve run time
'''
def unet(dimension=True):
    """
    Assumes 2.5D, where input_size = (256, 256, 3), otherwise 2D is input size = (256, 256, 1)
    """
    #Cretaes correct input size based on dimension
    if dimension:
        input_size = (256, 256, 3)
    else:
        input_size = (256, 256, 1)
    
    inputs = Input(input_size)

    # First DownConvolution / Encoder Leg will begin, so start with Conv2D
    conv1 = Conv2D(filters = 16, kernel_size = (3, 3), padding = "same")(inputs)
    bn1   = Activation("relu")(conv1)
    conv1 = Conv2D(filters = 16, kernel_size = (3, 3), padding = "same")(bn1)
    bn1   = BatchNormalization(axis = 3)(conv1)
    bn1   = Activation("relu")(bn1)
    pool1 = MaxPooling2D(pool_size = (2, 2))(bn1)

    conv2 = Conv2D(filters = 32, kernel_size = (3, 3), padding = "same")(pool1)
    bn2   = Activation("relu")(conv2)
    conv2 = Conv2D(filters = 32, kernel_size = (3, 3), padding = "same")(bn2)
    bn2   = BatchNormalization(axis = 3)(conv2)
    bn2   = Activation("relu")(bn2)
    pool2 = MaxPooling2D(pool_size = (2, 2))(bn2)

    conv3 = Conv2D(filters = 64, kernel_size = (3, 3), padding = "same")(pool2)
    bn3   = Activation("relu")(conv3)
    conv3 = Conv2D(filters = 64, kernel_size = (3, 3), padding = "same")(bn3)
    bn3   = BatchNormalization(axis = 3)(conv3)
    bn3   = Activation("relu")(bn3)
    pool3 = MaxPooling2D(pool_size = (2, 2))(bn3)

    conv4 = Conv2D(filters = 128, kernel_size = (3, 3), padding = "same")(pool3)
    bn4   = Activation("relu")(conv4)
    conv4 = Conv2D(filters = 128, kernel_size = (3, 3), padding = "same")(bn4)
    bn4   = BatchNormalization(axis = 3)(conv4)
    bn4   = Activation("relu")(bn4)
    pool4 = MaxPooling2D(pool_size = (2, 2))(bn4)

    conv5 = Conv2D(filters = 256, kernel_size = (3, 3), padding = "same")(pool4)
    bn5   = Activation("relu")(conv5)
    conv5 = Conv2D(filters = 256, kernel_size = (3, 3), padding = "same")(bn5)
    bn5   = BatchNormalization(axis = 3)(conv5)
    bn5   = Activation("relu")(bn5)

    """ Now UpConvolution / Decoder Leg will begin, so start with Conv2DTranspose
    The gray arrows (in the above image) indicate the skip connections that concatenate the encoder feature map with the decoder, which helps the backward flow of gradients for improved training. """
    """ After every concatenation we again apply two consecutive regular convolutions so that the model can learn to assemble a more precise output """

    up6   = concatenate([Conv2DTranspose(128, kernel_size = (2, 2), strides = (2, 2), padding = "same")(bn5), conv4], axis = 3)
    conv6 = Conv2D(filters = 128, kernel_size = (3, 3), padding = "same")(up6)
    bn6   = Activation("relu")(conv6)
    conv6 = Conv2D(filters = 128, kernel_size = (3, 3), padding = "same")(bn6)
    bn6   = BatchNormalization(axis = 3)(conv6)
    bn6   = Activation("relu")(bn6)

    up7   = concatenate([Conv2DTranspose(64, kernel_size = (2, 2), strides = (2, 2), padding = "same")(bn6), conv3], axis = 3)
    conv7 = Conv2D(filters = 64, kernel_size = (3, 3), padding = "same")(up7)
    bn7   = Activation("relu")(conv7)
    conv7 = Conv2D(filters = 64, kernel_size = (3, 3), padding = "same")(bn7)
    bn7   = BatchNormalization(axis = 3)(conv7)
    bn7   = Activation("relu")(bn7)

    up8   = concatenate([Conv2DTranspose(32, kernel_size = (2, 2), strides = (2, 2), padding = "same")(bn7), conv2], axis = 3)
    conv8 = Conv2D(filters = 32, kernel_size = (3, 3), padding = "same")(up8)
    bn8   = Activation("relu")(conv8)
    conv8 = Conv2D(filters = 32, kernel_size = (3, 3), padding = "same")(bn8)
    bn8   = BatchNormalization(axis = 3)(conv8)
    bn8   = Activation("relu")(bn8)

    up9   = concatenate([Conv2DTranspose(16, kernel_size = (2, 2), strides = (2, 2), padding = "same")(bn8), conv1], axis = 3)
    conv9 = Conv2D(filters = 16, kernel_size = (3, 3), padding = "same")(up9)
    bn9   = Activation("relu")(conv9)
    conv9 = Conv2D(filters = 16, kernel_size = (3, 3), padding = "same")(bn9)
    bn9   = BatchNormalization(axis = 3)(conv9)
    bn9   = Activation("relu")(bn9)

    conv10 = Conv2D(filters = 1, kernel_size = (1, 1), activation = "sigmoid")(bn9)

    return Model(inputs = [inputs], outputs = [conv10])

# function to create dice coefficient (from Markus' notebook)
def dice_coef(y_true, y_pred, smooth = 100):
    y_true_flatten = K.flatten(y_true)
    y_pred_flatten = K.flatten(y_pred)

    intersection = K.sum(y_true_flatten * y_pred_flatten)
    union = K.sum(y_true_flatten) + K.sum(y_pred_flatten)
    return (2 * intersection + smooth) / (union + smooth)

# function to create dice loss (from Markus' notebook)
def dice_loss(y_true, y_pred, smooth = 100):
    return -dice_coef(y_true, y_pred, smooth)

# function to create iou coefficient (from Markus' notebook)
def iou_coef(y_true, y_pred, smooth = 100):
    intersection = K.sum(y_true * y_pred)
    sum = K.sum(y_true + y_pred)
    iou = (intersection + smooth) / (sum - intersection + smooth)
    return iou
