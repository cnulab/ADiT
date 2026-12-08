import torch
import os
import glob
from dataset import ADDataset
import json
from torch.utils.data import DataLoader



class M2ADDataset(ADDataset):
    def __init__(self, root, dataset_name, transform=None, gt_transform=None, image_size=None, phase='all', category = None):
        if category is None:
            category = [category for category in os.listdir(root) if not category.endswith('json')]
        super().__init__(root, dataset_name, transform, gt_transform, image_size, phase, category)

    def load_dataset(self):
        samples = []

        for idx, category in enumerate(self.category):

            cls_info = json.load(open(f'{self.root}/meta_unsupervised.json', 'r'))

            if self.phase == 'train':
                data_cls = cls_info['train'][category]
            elif self.phase == 'test':
                data_cls = cls_info['test'][category]
            else:
                data_cls = cls_info['train'][category] + cls_info['test'][category]

            for data in data_cls:
                if data['image_anomaly'] == 0:
                    img_path = f"{self.root}/{data['img_path']}"
                    if os.path.exists(img_path):
                        info_img = {
                            'img_path': img_path,
                            'mask_path': '',
                            'cls_name': category,
                            'dataset_name': self.dataset_name,
                            'anomaly_name': 'good',
                            'anomaly_label': 0,
                        }
                        samples.append(info_img)
                else:
                    mask_path = f"{self.root}/{data['mask_path']}"
                    img_path = f"{self.root}/{data['img_path']}"
                    if os.path.exists(img_path) and os.path.exists(mask_path):
                        info_img = {
                            'img_path': img_path,
                            'mask_path': mask_path,
                            'cls_name': category,
                            'dataset_name': self.dataset_name,
                            'anomaly_name': data['object_name'].split('_')[0],
                            'anomaly_label': 1,
                        }
                        samples.append(info_img)
                    # else:
                    #     print('Warning: file {} or its mask does not exist.'.format(img_path))

        return samples



if __name__ == '__main__':
    import os
    os.environ['OMP_NUM_THREADS'] = '4'
    dataset = M2ADDataset('M2AD', dataset_name='M2AD', image_size=512)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False)
    from tqdm import tqdm
    for data in tqdm(dataloader):
        pass