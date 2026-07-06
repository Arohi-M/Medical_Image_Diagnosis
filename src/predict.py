import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load trained model
model = tf.keras.models.load_model("models/pneumonia_cnn.keras")

# Path of image to test
img_path = "dataset/chest_xray/test/NORMAL/IM-0001-0001.jpeg"

# Load image
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# Prediction
prediction = model.predict(img_array)

print("Prediction Score:", prediction[0][0])

if prediction[0][0] >= 0.5:
    print("Prediction : PNEUMONIA")
else:
    print("Prediction : NORMAL")