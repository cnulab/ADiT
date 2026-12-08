from m2ad_dataset import *
from manta_dataset import *
from mvtec_dataset import *
from realiad_dataset import *
from reinad_dataset import *
from torch.utils.data import DataLoader, ConcatDataset


if __name__ == '__main__':
    image_size = 512
    M2AD_dataset = M2ADDataset('M2AD', dataset_name='M2AD', image_size=image_size)
    MANTA_dataset = MANTADataset('MANTA', dataset_name='MANTA', image_size=image_size)
    RealIAD_Variety_dataset = RealIADLikeDataset('Real-IAD-Variety', dataset_name='Real-IAD-Variety', image_size=image_size)
    CAD_dataset = MVTecLikeDataset('3CAD', dataset_name='3CAD', image_size=image_size)
    ReinAD_dataset = ReinADDataset('ReinAD', dataset_name='ReinAD', image_size=image_size)

    train_data_list = [MANTA_dataset, M2AD_dataset, RealIAD_Variety_dataset, CAD_dataset, ReinAD_dataset]
    train_data = ConcatDataset(train_data_list)
    print(len(train_data))
    print(sum([dataset.get_anomaly_sample_conut() for dataset in train_data_list]))




