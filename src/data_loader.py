import tensorflow as tf

# Image size
IMG_HEIGHT = 224
IMG_WIDTH = 224

# Batch size
BATCH_SIZE = 32

# Training dataset
train_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/chest_xray/train",
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE
)
# Validation dataset
val_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/chest_xray/val",
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE
)

# Test dataset
test_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/chest_xray/test",
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE
)
# Normalize pixel values
normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)

train_dataset = train_dataset.map(
    lambda images, labels: (normalization_layer(images), labels)
)

val_dataset = val_dataset.map(
    lambda images, labels: (normalization_layer(images), labels)
)

test_dataset = test_dataset.map(
    lambda images, labels: (normalization_layer(images), labels)
)
print("Training dataset loaded successfully.")
print("Validation dataset loaded successfully.")
print("Test dataset loaded successfully.")