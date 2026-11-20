# The base code example from Copilot used to build the fractal structure
import tensorflow as tf
from tensorflow.keras import layers, Model

def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    return x

def fractal_unet_block(x, filters, depth):
    if depth == 0:
        return conv_block(x, filters)

    # Downsample
    down = layers.MaxPooling2D()(x)
    down = fractal_unet_block(down, filters * 2, depth - 1)

    # Upsample
    up = layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(down)

    # Merge skip connection
    merged = layers.concatenate([x, up])
    return conv_block(merged, filters)

def fractal_unet_block(x, filters, depth):
    if depth == 0:
        return conv_block(x, filters)

    # Downsample
    down = layers.MaxPooling2D()(x)
    down = fractal_unet_block(down, filters * 2, depth - 1)

    # Upsample
    up = layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(down)

    # Merge skip connection
    merged = layers.concatenate([x, up])
    return conv_block(merged, filters)

def build_fractal_unet(input_shape=(256,256,1), base_filters=64, depth=3):
    inputs = layers.Input(input_shape)
    outputs = fractal_unet_block(inputs, base_filters, depth)
    outputs = layers.Conv2D(1, 1, activation="sigmoid")(outputs)
    return Model(inputs, outputs)

model = build_fractal_unet()
model.summary()

model.compile(optimizer="adam", loss="binary_crossentropy")
model.fit(train_images, train_masks, batch_size=8, epochs=50)

# References cited by Copilot
# https://pyimagesearch.com/2022/02/21/u-net-image-segmentation-in-keras/
# https://github.com/gabrielfruet/unet
# https://colab.research.google.com/github/VidushiBhatia/U-Net-Implementation/blob/main/U_Net_for_Image_Segmentation_From_Scratch_Using_TensorFlow_v4.ipynb