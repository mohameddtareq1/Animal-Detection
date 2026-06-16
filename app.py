import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.utils import resample
from sklearn.model_selection import train_test_split
#from keras.preprocessing.image import ImageDataGenerator
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.applications.vgg16 import VGG16
from sklearn.metrics import f1_score


# from tensorflow import keras
# from keras import layers, models
# from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
# import sys


# sys.path.append('D:\My stuff/College/DataScience')

# root = "D:\My stuff/College/DataScience/raw-img"

# translate = {
#     "cane": "dog",
#     "cavallo": "horse",
#     "elefante": "elephant",
#     "farfalla": "Butterfly",
#     "gallina": "hen",
#     "gatto": "cat",
#     "mucca": "cow",
#     "pecora": "sheep",
#     "ragno": "spider",
#     "scoiattolo": "squirrel"
# }

# data = []

# for folder_name in os.listdir(root):
#     folder_path = os.path.join(root, folder_name)
#     if not os.path.isdir(folder_path):
#         continue

#     eng_label = translate.get(folder_name, folder_name)

#     for file in os.listdir(folder_path):
#         if file.lower().endswith((".jpg", ".jpeg", ".png")):
#             data.append({
#                 "label": eng_label,
#                 "path": os.path.join(folder_path, file)
#             })

# df = pd.DataFrame(data)
# df.head()



# heights = []
# widths = []
# file_types = []
# color_modes = []

# for path in df["path"]:
#     try:
#         with Image.open(path) as img:
#             w, h = img.size
#             widths.append(w)
#             heights.append(h)
#             file_types.append(os.path.splitext(path)[1].lower())
#             color_modes.append(img.mode)
#     except Exception as e:
#         print(f"Error reading {path}: {e}")

# df["width"] = widths
# df["height"] = heights
# df["file_type"] = file_types
# df["color_mode"] = color_modes

# df = df[df['color_mode'] == 'RGB']


# print(df['color_mode'].value_counts())

# df.to_csv("image_metadata.csv", index=False)


# #Reading data from csv
df=pd.read_csv("image_metadata.csv")


train_df, test_df = train_test_split(
    df, 
    test_size=0.2,  
    stratify=df['label'],
    random_state=42
)



#Preprocessing and Data Augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    fill_mode='nearest',
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True
    )

test_datagen = ImageDataGenerator(rescale=1./255)  

train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_df,
    x_col='path',
    y_col='label',
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    shuffle=True,
    seed=42
)

test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_df,
    x_col='path',
    y_col='label',
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    shuffle=False  
)

# print(train_generator.class_indices)
# for class_name, class_idx in train_generator.class_indices.items():
#     print(f"  {class_name}: {class_idx}")




# 
# model = keras.Sequential()



# model.add(layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(128, 128, 3)))
# model.add(layers.BatchNormalization())
# model.add(layers.Conv2D(32, (3, 3), activation='relu', padding='same'))
# model.add(layers.BatchNormalization())
# model.add(layers.MaxPooling2D((2, 2)))
# model.add(layers.Dropout(0.25))

# model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same'))
# model.add(layers.BatchNormalization())
# model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same'))
# model.add(layers.BatchNormalization())
# model.add(layers.MaxPooling2D((2, 2)))
# model.add(layers.Dropout(0.25))

# model.add(layers.Flatten())

# model.add(layers.Dense(256, activation='relu'))
# model.add(layers.BatchNormalization())
# model.add(layers.Dropout(0.5))
# model.add(layers.Dense(128, activation='relu'))
# model.add(layers.BatchNormalization())
# model.add(layers.Dropout(0.5))

# model.add(layers.Dense(len(train_generator.class_indices), activation='softmax'))


# model.summary()



# op = keras.optimizers.Adam(learning_rate=0.0005)

# model.compile(optimizer=op,
#               loss='categorical_crossentropy',
#               metrics=['accuracy'])


# callbacks = [
#     EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True),
#     ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.00001),
#     ModelCheckpoint('best_model.keras', monitor='val_accuracy', save_best_only=True)
# ]

# history_model=model.fit(train_generator,epochs=20,validation_data = test_generator,callbacks=callbacks)
# test_loss, test_accuracy = model.evaluate(test_generator)
# y_pred=model.predict(test_generator)


import seaborn as sns
from sklearn.metrics import confusion_matrix

# cm=confusion_matrix(test_generator.classes, np.argmax(y_pred, axis=-1))

# plt.figure(figsize=(10, 10))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',  
#             xticklabels=train_generator.class_indices.keys(),
#             yticklabels=train_generator.class_indices.keys())
# plt.ylabel('Actual')
# plt.xlabel('Predicted')
# plt.title('Confusion Matrix')
# plt.show()
# plt.savefig('confusion_matrix_model.png')


# plt.plot(history_model.history['accuracy'], label='Train Accuracy')
# plt.plot(history_model.history['val_accuracy'], label='Validation Accuracy')
# plt.title('Model Accuracy')
# plt.xlabel('Epochs')
# plt.ylabel('Accuracy')
# plt.legend()
# plt.show()
# plt.savefig('accuracy_plot_model.png')





# #Pre trained model MobileNetV2

# from keras.applications import MobileNetV2
# from keras.layers import GlobalAveragePooling2D, Dense, Dropout
# from keras import Model


# mobilenet_base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(128, 128, 3))
# mobilenet_base.trainable = False


# x = mobilenet_base.output
# x = GlobalAveragePooling2D()(x)  
# x = Dense(256, activation='relu')(x)
# x = Dropout(0.5)(x)

# output = Dense(10, activation='softmax')(x)

# model_mobilenet = Model(inputs=mobilenet_base.input, outputs=output)

# model_mobilenet.summary()

# model_mobilenet.compile(optimizer='adam',
#                        loss='categorical_crossentropy',
#                        metrics=['accuracy'])

# history_mobilenet = model_mobilenet.fit(
#     train_generator,  
#     epochs=10,
#     validation_data=test_generator,
#     verbose=1
# )

# test_loss, test_accuracy = model_mobilenet.evaluate(test_generator)
# y_pred = model_mobilenet.predict(test_generator)
# y_pred_classes = np.argmax(y_pred, axis=1)
# y_true = test_generator.classes

# f1_macro = f1_score(y_true, y_pred_classes, average='macro')
# f1_weighted = f1_score(y_true, y_pred_classes, average='weighted')

# print(f"\nMobileNetV2 Results:")
# print(f"Test Accuracy: {test_accuracy*100:.2f}%")
# print(f"F1-Score (Macro): {f1_macro:.4f}")
# print(f"F1-Score (Weighted): {f1_weighted:.4f}")





# cm_mobilenet = confusion_matrix(y_true, y_pred_classes)
# plt.figure(figsize=(10, 10))
# sns.heatmap(cm_mobilenet, annot=True, fmt='d', cmap='Blues',
#             xticklabels=train_generator.class_indices.keys(),
#             yticklabels=train_generator.class_indices.keys())
# plt.ylabel('Actual')
# plt.xlabel('Predicted')
# plt.title('Confusion Matrix - MobileNetV2')
# plt.show()
# plt.savefig('confusion_matrix_mobilenet.png')


# plt.plot(history_mobilenet.history['accuracy'], label='Train Accuracy')
# plt.plot(history_mobilenet.history['val_accuracy'], label='Validation Accuracy')
# plt.title('MobileNetV2 Model Accuracy')
# plt.xlabel('Epochs')
# plt.ylabel('Accuracy')
# plt.legend()
# plt.show()
# plt.savefig('accuracy_plot_mobilenet.png')




# from keras.models import load_model

# best_model = load_model('best_model.keras')

# test_loss, test_accuracy = best_model.evaluate(test_generator)
# print(f"\nBest Model Results:")
# print(f"Test Accuracy: {test_accuracy*100:.2f}%")
# print(f"Test Loss: {test_loss:.4f}")
# # Predict on new data
# predictions = best_model.predict(test_generator)

# predicted_classes = np.argmax(predictions, axis=1)


# cm=confusion_matrix(test_generator.classes, predicted_classes)
# plt.figure(figsize=(10, 10))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',  
#             xticklabels=train_generator.class_indices.keys(),
#             yticklabels=train_generator.class_indices.keys())
# plt.ylabel('Actual')
# plt.xlabel('Predicted')
# plt.title('Confusion Matrix - Best Model')
# plt.show()
# plt.savefig('confusion_matrix_best_model.png')

#import joblib 
from keras.models import load_model
from keras
