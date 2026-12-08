import torch
import os
import glob
from dataset import ADDataset
import json
from torch.utils.data import DataLoader


class ReinADDataset(ADDataset):
    def __init__(self, root, dataset_name, transform=None, gt_transform=None, image_size=None, phase='all', category = None):
        if category is None:
            category = [category for category in os.listdir(root) if not category.endswith('json')]
        super().__init__(root, dataset_name, transform, gt_transform, image_size, phase, category)

    def load_dataset(self):
        samples = []

        for idx, category in enumerate(self.category):
            cls_info = json.load(open(f'{self.root}/{category}.json', 'r'))

            data_cls = cls_info['samples']

            for data in data_cls:
                if data['anomaly_class'] == 'OK':
                    info_img = {
                        'img_path': f"{self.root}/{data['image_path']}",
                        'mask_path': '',
                        'cls_name': category,
                        'dataset_name': self.dataset_name,
                        'anomaly_name': 'good',
                        'anomaly_label': 0,
                    }
                    samples.append(info_img)

                else:
                    info_img = {
                        'img_path': f"{self.root}/{data['image_path']}",
                        'mask_path': f"{self.root}/{data['mask_path']}",
                        'cls_name': category,
                        'dataset_name': self.dataset_name,
                        'anomaly_name': data['anomaly_class'],
                        'anomaly_label': 1,
                    }
                    samples.append(info_img)

        return samples



if __name__ == '__main__':
    dataset = ReinADDataset('ReinAD_Extract', dataset_name='ReinAD', image_size=512)
    print(len(dataset))
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False)
    from tqdm import tqdm
    for data in tqdm(dataloader):
        pass