import os
import shutil
from pathlib import Path
import random
from collections import defaultdict

TOTAL_IMAGES = 500  
NUM_TEST_IMAGES = 100

TRAIN_RATIO = 0.8
VAL_RATIO = 0.2  

SOURCE_IMAGES = 'dataset_yolo/images'
SOURCE_LABELS = 'dataset_yolo/labels'

TRAIN_IMAGES = 'dataset_yolo/train/images'
TRAIN_LABELS = 'dataset_yolo/train/labels'
VAL_IMAGES = 'dataset_yolo/val/images'
VAL_LABELS = 'dataset_yolo/val/labels'
TEST_IMAGES = 'dataset_yolo/test/images'
TEST_LABELS = 'dataset_yolo/test/labels'

class_names = {0: 'car', 1: 'motorcycle', 2: 'truck', 3: 'bus'}
MIN_PER_CLASS = 10
MIN_VAL_PER_CLASS = 3
MIN_TEST_PER_CLASS = 5

def get_classes_in_image(img_path, labels_dir):
    label_path = Path(labels_dir) / img_path.with_suffix('.txt').name
    classes = set()
    if label_path.exists():
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    classes.add(int(parts[0]))
    return classes

def move_image_and_label(img_path, src_labels, dest_img_dir, dest_label_dir):
    shutil.move(str(img_path), str(Path(dest_img_dir) / img_path.name))
    label_path = Path(src_labels) / img_path.with_suffix('.txt').name
    if label_path.exists():
        shutil.move(str(label_path), str(Path(dest_label_dir) / label_path.name))

all_images = list(Path(SOURCE_IMAGES).glob('*.jpg'))

used_images = set()
for folder in [TRAIN_IMAGES, VAL_IMAGES, TEST_IMAGES]:
    used_images.update([img.name for img in Path(folder).glob('*.jpg')])

available_for_test = [img for img in all_images if img.name not in used_images]
NUM_TEST_IMAGES = min(NUM_TEST_IMAGES, len(available_for_test))

images_by_class_test = defaultdict(list)
for img in available_for_test:
    classes = get_classes_in_image(img, SOURCE_LABELS)
    for c in classes:
        images_by_class_test[c].append(img)

selected_test = set()
for class_id in class_names.keys():
    available = images_by_class_test.get(class_id, [])
    to_select = min(MIN_TEST_PER_CLASS, len(available))
    random.seed(42 + class_id)
    selected_test.update(random.sample(available, to_select))

remaining_needed = NUM_TEST_IMAGES - len(selected_test)
if remaining_needed > 0:
    remaining_pool = [img for img in available_for_test if img not in selected_test]
    selected_test.update(random.sample(remaining_pool, min(remaining_needed, len(remaining_pool))))
selected_test = list(selected_test)

os.makedirs(TEST_IMAGES, exist_ok=True)
os.makedirs(TEST_LABELS, exist_ok=True)
for img in selected_test:
    move_image_and_label(img, SOURCE_LABELS, TEST_IMAGES, TEST_LABELS)

remaining_images = [img for img in all_images if img not in selected_test]
NUM_TRAIN_VAL = min(TOTAL_IMAGES, len(remaining_images))
selected_train_val = remaining_images[:NUM_TRAIN_VAL]

images_by_class_tv = defaultdict(list)
for img in selected_train_val:
    classes = get_classes_in_image(img, SOURCE_LABELS)
    if classes:
        main_class = min(classes)  
        images_by_class_tv[main_class].append(img)

train_images, val_images = [], []
for class_id, imgs in images_by_class_tv.items():
    random.seed(42 + class_id)
    random.shuffle(imgs)
    split_point = int(len(imgs) * TRAIN_RATIO)
    train_images.extend(imgs[:split_point])
    val_images.extend(imgs[split_point:])

# Crear carpetas y mover imágenes
os.makedirs(TRAIN_IMAGES, exist_ok=True)
os.makedirs(TRAIN_LABELS, exist_ok=True)
os.makedirs(VAL_IMAGES, exist_ok=True)
os.makedirs(VAL_LABELS, exist_ok=True)

for img in train_images:
    move_image_and_label(img, SOURCE_LABELS, TRAIN_IMAGES, TRAIN_LABELS)

for img in val_images:
    move_image_and_label(img, SOURCE_LABELS, VAL_IMAGES, VAL_LABELS)

print(f'El dataset de entrenamiento tiene {len(train_images)} imágenes.')
print(f'El dataset de validación tiene {len(val_images)} imágenes.')
print(f'El dataset de test tiene {len(selected_test)} imágenes.')





