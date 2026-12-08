import torch
import os
import glob
from dataset import ADDataset
from torch.utils.data import DataLoader
from pathlib import Path

class MANTADataset(ADDataset):
    def __init__(self, root, dataset_name, transform=None, gt_transform=None, image_size=None, phase='all', category = None):
        if category is None:
            category = [ category.replace(f'{root}/', '') for category in glob.glob(f'{root}/*/*') ]
        super().__init__(root, dataset_name, transform, gt_transform, image_size, phase, category)

    def load_dataset(self):
        samples = []
        for idx, category in enumerate(self.category):
            if self.phase in ['train', 'all']:
                img_root = os.path.join(self.root, category, 'train', 'good')
                img_paths = glob.glob(img_root + "/*.png") + \
                            glob.glob(img_root + "/*.JPG") + \
                            glob.glob(img_root + "/*.jpg") + \
                            glob.glob(img_root + "/*.jpeg") + \
                            glob.glob(img_root + "/*.bmp")
                for img_path in img_paths:
                    samples.append({
                            'img_path': img_path,
                            'mask_path': '',
                            'cls_name': category,
                            'dataset_name': self.dataset_name,
                            'anomaly_name': 'good',
                            'anomaly_label': 0,
                    })

            if self.phase in ['test', 'all']:
                img_root = os.path.join(self.root, category, 'test')
                defect_types = os.listdir(img_root)

                for defect_type in defect_types:
                    if defect_type == 'good':
                        img_paths = glob.glob(os.path.join(img_root, defect_type) + "/*.png") + \
                                    glob.glob(os.path.join(img_root, defect_type) + "/*.JPG") + \
                                    glob.glob(os.path.join(img_root, defect_type) + "/*.jpg") + \
                                    glob.glob(os.path.join(img_root, defect_type) + "/*.jpeg") + \
                                    glob.glob(os.path.join(img_root, defect_type) + "/*.bmp")
                        for img_path in img_paths:
                            samples.append({
                                'img_path': img_path,
                                'mask_path': '',
                                'cls_name': category,
                                'dataset_name': self.dataset_name,
                                'anomaly_name': 'good',
                                'anomaly_label': 0,
                            })
                    else:
                        img_paths = glob.glob(os.path.join(img_root, defect_type) + "/*.png") + \
                                    glob.glob(os.path.join(img_root, defect_type) + "/*.JPG") + \
                                    glob.glob(os.path.join(img_root, defect_type) + "/*.jpg") + \
                                    glob.glob(os.path.join(img_root, defect_type) + "/*.jpeg") + \
                                    glob.glob(os.path.join(img_root, defect_type) + "/*.bmp")

                        gt_path = os.path.join(self.root, category, 'ground_truth', defect_type)
                        gt_paths = glob.glob(gt_path + "/*.png")
                        img_paths.sort()
                        gt_paths.sort()
                        assert len(img_paths) == len(gt_paths)

                        for img_path, gt_path in zip(img_paths, gt_paths):
                            samples.append({
                                'img_path': img_path,
                                'mask_path': gt_path,
                                'cls_name': category,
                                'dataset_name': self.dataset_name,
                                'anomaly_name': defect_type,
                                'anomaly_label': 1,
                            })
        return samples


if __name__ == '__main__':
    dataset = MANTADataset('MANTA', dataset_name='MANTA', image_size=512)
    dataloader = DataLoader(dataset, batch_size=16, num_workers=4)
    from tqdm import tqdm
    for data in tqdm(dataloader):
        pass