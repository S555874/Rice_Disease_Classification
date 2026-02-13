import os
import shutil
import random

def split_data(source_dir, train_dir, val_dir, split_ratio=0.8):
    for category in os.listdir(source_dir):
        category_path = os.path.join(source_dir, category)
        images = os.listdir(category_path)
        random.shuffle(images)
        
        train_size = int(len(images) * split_ratio)
        train_images = images[:train_size]
        val_images = images[train_size:]

        os.makedirs(os.path.join(train_dir, category), exist_ok=True)
        os.makedirs(os.path.join(val_dir, category), exist_ok=True)

        for img in train_images:
            shutil.copy(os.path.join(category_path, img), os.path.join(train_dir, category, img))
        
        for img in val_images:
            shutil.copy(os.path.join(category_path, img), os.path.join(val_dir, category, img))

source_dir = 'dataset/source'
train_dir = 'dataset/train'
val_dir = 'dataset/val'

split_data(source_dir, train_dir, val_dir, split_ratio=0.8)
