import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from PIL import Image

# Set up directory paths
dataset_dir = "dataset"
# Image size and batch size
img_size = (128, 128)
batch_size = 32

# Data augmentation
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# Function to check if an image file is valid
def is_valid_image(file_path):
    try:
        with Image.open(file_path) as img:
            img.verify()  # Verify the image is not corrupted
        return True
    except (IOError, SyntaxError) as e:
        print(f"Skipping invalid image: {file_path} - {e}")
        return False

# Function to load and preprocess images
def load_and_preprocess_image(file_path):
    img = tf.io.read_file(file_path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, img_size)
    img = img / 255.0  # Normalize to [0,1]
    return img

# Function to create labeled dataset
def prepare_dataset(directory, subset):
    file_paths = []
    labels = []
    class_names = sorted(os.listdir(directory))

    print("Image counts per class:")
    for label, class_name in enumerate(class_names):
        class_dir = os.path.join(directory, class_name)
        if os.path.isdir(class_dir):
            class_files = [f for f in os.listdir(class_dir) if f.lower().endswith(('png', 'jpg', 'jpeg'))]
            print(f"{class_name}: {len(class_files)} images")
            for file_name in class_files:
                file_path = os.path.join(class_dir, file_name)
                if is_valid_image(file_path):
                    file_paths.append(file_path)
                    labels.append(label)

    total_images = len(file_paths)
    print(f"Total images in {subset} set: {total_images}")

    # Create a TensorFlow dataset
    dataset = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    dataset = dataset.map(lambda x, y: (load_and_preprocess_image(x), y), 
                           num_parallel_calls=tf.data.AUTOTUNE)
    if subset == 'training':
        dataset = dataset.shuffle(len(file_paths)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    else:
        dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset, class_names

# Load training and validation datasets
train_data, class_names = prepare_dataset(dataset_dir, subset='training')
val_data, _ = prepare_dataset(dataset_dir, subset='validation')

print(f"Class names: {class_names}")

# Model architecture
model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),
    data_augmentation,
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

# Compile the model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Model summary
model.summary()

# Train the model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)

# Plot training history
plt.plot(history.history['accuracy'], label='accuracy')
plt.plot(history.history['val_accuracy'], label='val_accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')
plt.show()

# Evaluate the model
test_loss, test_acc = model.evaluate(val_data, verbose=2)
print(f"Test accuracy: {test_acc}")

# Save the model
model.save("flags_vs_coatofarms_model.h5")

print("Model training complete and saved as 'flags_vs_coatofarms_model.h5'")
