"""Standard U-Net architecture.

Implements a 2D encoder-decoder CNN with skip connections.

The encoder reduces spatial resolution and increases feature depth from 16 to 256 filters.
The decoder restores spatial resolution using transposed convolutions and skip connections.

The network supports:
- 2D input: one axial CT slice (256, 256, 1).
- 2.5D input: three adjacent axial slices (256, 256, 3).

Both configurations predict the segmentation of the center slice.
The final softmax layer produces four class probabilities per pixel: background, kidney, tumor, and cyst.

Adapted from Markus' "Unet architecture.ipynb" notebook.
The filter progression was reduced from 64-1024 to 16-256 to reduce computational cost.
"""

from tensorflow.keras.layers import Input, Activation, BatchNormalization, Conv2D, Conv2DTranspose, MaxPooling2D, concatenate
from tensorflow.keras.models import Model

def unet(input_size = (256, 256, 3)):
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

    # Softmax converts the four scores at each pixel into probabilities that sum to 1.
    conv10 = Conv2D(filters = 4, kernel_size = (1, 1), activation = "softmax", dtype = "float32")(bn9)

    return Model(inputs = [inputs], outputs = [conv10])
