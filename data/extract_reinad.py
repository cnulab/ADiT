import glob
import json
import os
import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm

files = glob.glob("ReinAD/test/*") + glob.glob("ReinAD/train/*")
save_root = 'ReinAD_Extract'
image_size = 512


for file in tqdm(files, total=len(files)):
    category_name = os.path.basename(file).replace('.h5', '')
    anomaly_num = 0
    normal_num = 0
    meta_jsons = []

    with h5py.File(file, 'r') as f:
        for key in f['Images']:

            if key.startswith("Anomaly"):
                images = np.array(f['Images'][key])
                masks = np.array(f['Masks'][key])
                for idx, (image, mask) in enumerate(zip(images, masks)):
                    image_save_root = os.path.join(save_root, category_name, 'NG')
                    mask_save_root = os.path.join(save_root, category_name, 'GT')
                    os.makedirs(image_save_root, exist_ok=True)
                    os.makedirs(mask_save_root, exist_ok=True)

                    image_name = f"{anomaly_num:05}.png"
                    Image.fromarray(image.astype(np.uint8)).resize((image_size, image_size),
                                                                   resample=Image.Resampling.BILINEAR).save(
                        os.path.join(image_save_root, image_name))
                    mask = np.repeat(mask[..., None], 3, -1) * 255
                    Image.fromarray(mask.astype(np.uint8)).resize((image_size, image_size),
                                                                  resample=Image.Resampling.NEAREST).save(
                        os.path.join(mask_save_root, image_name))
                    meta_jsons.append({
                        'category': category_name,
                        'anomaly_class': "NG",
                        "image_path": os.path.join(category_name, 'NG', image_name),
                        "mask_path": os.path.join(category_name, 'GT', image_name),
                    })
                    anomaly_num += 1

            else:
                images = np.array(f['Images'][key])
                for idx, image in enumerate(images):
                    image_save_root = os.path.join(save_root, category_name, 'OK')
                    os.makedirs(image_save_root, exist_ok=True)
                    image_name = f"{normal_num:05}.png"
                    Image.fromarray(image.astype(np.uint8)).resize((image_size, image_size), resample=Image.Resampling.BILINEAR).save(os.path.join(image_save_root, image_name))
                    meta_jsons.append({
                        'category': category_name,
                        'anomaly_class': "OK",
                        "image_path": os.path.join(category_name, 'OK', image_name),
                        "mask_path": ""
                    })
                    normal_num += 1

    with open(os.path.join(save_root,f'{category_name}.json'), 'w', encoding='utf-8') as f:
        json.dump({'samples': meta_jsons}, f, ensure_ascii=False, indent=4)
