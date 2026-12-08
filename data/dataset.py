import torch
import os
import glob
import numpy as np
from torchvision import transforms
from PIL import Image


class ADDataset(torch.utils.data.Dataset):

    def __init__(self, root, dataset_name, transform=None, gt_transform=None, image_size=None, phase='all', category = None):

        self.root = root
        self.dataset_name = dataset_name

        if transform is None:
            assert image_size is not None
            self.data_transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225])])
        else:
            self.data_transform = transform

        if gt_transform is None:
            assert image_size is not None
            self.gt_transform = transforms.Compose([
                transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.NEAREST),
                transforms.ToTensor()])
        else:
            self.gt_transform = gt_transform

        if category is None:
            self.category = list(os.listdir(root))
        elif isinstance(category, str):
            self.category = [category]
        else:
            self.category = category
        self.category.sort()

        assert phase in ['train', 'test', 'all']
        self.phase = phase
        self.samples = self.load_dataset()


    def load_dataset(self):
        raise NotImplementedError

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image_path, mask_path, cls_name, dataset_name, anomaly_name, label = \
            sample['img_path'], sample['mask_path'], sample['cls_name'], sample['dataset_name'], sample['anomaly_name'], sample['anomaly_label']

        img = Image.open(image_path).convert('RGB')
        img = self.data_transform(img)

        if label == 0:
            gt = torch.zeros([1, img.size()[-2], img.size()[-2]])
        else:
            gt = Image.open(mask_path).convert('L')
            gt = self.gt_transform(gt)

        gt[gt != 0] = 1

        data = {
            'images': img,
            'gt_masks': gt,
            'labels': label,
            'cls_names': cls_name,
            'anomaly_names': anomaly_name,
            'dataset_names': dataset_name,
            'image_paths': image_path,
        }
        return data

    def get_anomaly_sample_conut(self):
        return sum([sample['anomaly_label'] for sample in self.samples])

