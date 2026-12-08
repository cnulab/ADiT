import glob
import json
import os
import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm


save_root = 'M2AD_Extract'
image_size = 512

files = glob.glob("M2AD/**/*.png",recursive=True)
files.sort()

for file in tqdm(files, total=len(files)):
    save_path = file.replace('M2AD', save_root)
    if os.path.exists(save_path):
        continue
    
    try:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        if file.find('/GT/') != -1:
            Image.open(file).resize((image_size, image_size), resample=Image.Resampling.NEAREST).save(save_path)
        else:
            Image.open(file).resize((image_size, image_size), resample=Image.Resampling.BILINEAR).save(save_path)
    except:
        continue
