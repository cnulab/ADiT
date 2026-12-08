import glob
import json
import os
import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm
import numpy as np
import argparse

parser = argparse.ArgumentParser(description='')
parser.add_argument('--c', type=str, default="")
args = parser.parse_args()

files = glob.glob(f"MANTA/{args.c}/*")
save_root = 'MANTA_Extract'
image_size = 512

for file in tqdm(files, total=len(files)):
    train_root = os.path.join(file, 'train', 'good')
    train_save_root = os.path.join(file.replace('MANTA', save_root), 'train', 'good')
    os.makedirs(train_save_root, exist_ok=True)

    for file_name in tqdm(os.listdir(train_root), desc=f'Extract {os.path.basename(file)} Train'):
        train_sample_path = os.path.join(train_root, file_name)
        image = np.array(Image.open(train_sample_path))
        H, W = image.shape[:2]
        view_images = np.split(image, 5, axis=1)
        for idx, view_image in enumerate(view_images):
            image_name = file_name.replace('.', f'_view{idx}.')
            Image.fromarray(view_image).resize((image_size, image_size), resample=Image.Resampling.BILINEAR).save(os.path.join(train_save_root, image_name))


    test_good_root = os.path.join(file, 'test', 'good')
    test_good_save_root = os.path.join(file.replace('MANTA', save_root), 'test', 'good')
    os.makedirs(test_good_save_root, exist_ok=True)

    for file_name in tqdm(os.listdir(test_good_root), desc=f'Extract {os.path.basename(file)} Test Good'):
        test_good_sample_path = os.path.join(test_good_root, file_name)
        image = np.array(Image.open(test_good_sample_path))
        H, W = image.shape[:2]
        view_images = np.split(image, 5, axis=1)
        for idx, view_image in enumerate(view_images):
            image_name = file_name.replace('.', f'_view{idx}.')
            Image.fromarray(view_image).resize((image_size, image_size), resample=Image.Resampling.BILINEAR).save(os.path.join(test_good_save_root, image_name))

    test_anomaly_images = [image for image in glob.glob(os.path.join(file, 'test', '*/*.png')) if image.find('good')==-1]
    test_anomaly_images.sort()
    GT_images = [image for image in glob.glob(os.path.join(file, 'ground_truth', '*/*.png'))]
    GT_images.sort()

    assert len(test_anomaly_images) == len(GT_images)
    for test_anomaly_image, GT_image in tqdm(zip(test_anomaly_images, GT_images),total=len(test_anomaly_images), desc=f'Extract {os.path.basename(file)} Test Anomaly'):
        sample_image = np.array(Image.open(test_anomaly_image))
        sample_GT = np.array(Image.open(GT_image))
        view_images = np.split(sample_image, 5, axis=1)
        view_gts = np.split(sample_GT, 5, axis=1)
        for idx, (view_image, view_gt) in enumerate(zip(view_images, view_gts)):
            if view_gt.any():
                view_image_save_name = test_anomaly_image.replace('.', f'_view{idx}.').replace('MANTA', save_root)
                view_gt_save_name = GT_image.replace('.', f'_view{idx}.').replace('MANTA', save_root)
                os.makedirs(os.path.dirname(view_gt_save_name), exist_ok=True)
                os.makedirs(os.path.dirname(view_image_save_name), exist_ok=True)

                Image.fromarray(view_image).resize((image_size, image_size), resample=Image.Resampling.BILINEAR).save(view_image_save_name)
                Image.fromarray(view_gt).resize((image_size, image_size), resample=Image.Resampling.NEAREST).save(view_gt_save_name)
