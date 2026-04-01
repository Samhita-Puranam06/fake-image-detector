import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ✅ Paths
train_path = "dataset/train"
val_path = "dataset/valid"

# ⚡ Speed-focused settings
IMG_SIZE = (128, 128)   # 🔥 smaller = faster
BATCH_SIZE = 64         # 🔥 larger batch = faster (if RAM allows)

# 🔥 Data Augmentation (light but effective)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.15,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

# 📂 Load data
train_data = train_datagen.flow_from_directory(
    train_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

val_data = val_datagen.flow_from_directory(
    val_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

print("Class indices:", train_data.class_indices)

# 🔥 EfficientNet (lighter input = faster)
base_model = EfficientNetB0(
    input_shape=(128, 128, 3),
    include_top=False,
    weights='imagenet'
)

# ✅ Phase 1: Freeze everything
base_model.trainable = False

# 🧠 Model
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.3),  # less dropout = faster learning
    Dense(1, activation='sigmoid')
])

# ⚙ Compile (slightly higher LR for speed)
model.compile(
    optimizer=Adam(learning_rate=3e-4),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# 🛑 Callbacks (auto speed control)
early_stop = EarlyStopping(patience=2, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(patience=1, factor=0.3, verbose=1)

# 🚀 Phase 1 (FAST learning)
print("\n🚀 Phase 1 Training")
model.fit(
    train_data,
    validation_data=val_data,
    epochs=6,
    callbacks=[early_stop, reduce_lr]
)

# 🔥 Phase 2: Fine-tuning (light)
print("\n🔥 Phase 2 Fine-tuning")

base_model.trainable = True

for layer in base_model.layers[:-30]:  # train only last layers
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(
    train_data,
    validation_data=val_data,
    epochs=4,
    callbacks=[early_stop]
)

# 💾 Save
model.save("model.keras")

print("✅ Fast training complete")