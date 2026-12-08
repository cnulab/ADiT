## Download Datasets  
### For Training
- ImageNet-1K [[Official]](https://www.kaggle.com/competitions/imagenet-object-localization-challenge/data)  
- DTD [[Official]](https://www.robots.ox.ac.uk/~vgg/data/dtd/)
- 3CAD [[Official]](https://github.com/ShuCvlab/3CAD/blob/main/train_utils/toolbox/datasets/README.md)
- M2AD [[Official]](https://huggingface.co/datasets/ChengYuQi99/M2AD)
- MANTA [[Official]](https://grainnet.github.io/MANTA)
- ReinAD [[Official]](https://huggingface.co/datasets/Tocmac/ReinAD)
- Real-IAD Variety [[Official]](https://huggingface.co/datasets/Real-IAD/Real-IAD_Variety)


### For Evaluation
- MVTec-AD [[Official]](https://www.mvtec.com/company/research/datasets/mvtec-ad/)  
- VisA [[Official]](https://github.com/amazon-science/spot-diff)
- Real-IAD [[Official]](https://realiad4ad.github.io/Real-IAD/)

### For Validation
- MPDD [[Official]](https://github.com/stepanje/mpdd)  

### Directory Structure

We organize the datasets above into the following directory structure. Place `data/` in the project root. Only representative categories, samples, and files are shown; `...` indicates omitted entries, and `*` denotes a filename pattern.

```text
data/
|-- imagenet/
|   `-- train/
|       |-- n01440764/
|       |   |-- n01440764_10482.JPEG
|       |   `-- ...
|       |-- n01443537/
|       `-- ...
|-- DTD/
|   `-- images/
|       |-- banded/
|       |   |-- banded_0075.jpg
|       |   `-- ...
|       |-- blotchy/
|       `-- ...
|-- 3CAD/
|   |-- Aluminum_Camera_Cover/
|   |   |-- train/good/
|   |   |-- test/
|   |   |   |-- good/
|   |   |   |-- aotu/
|   |   |   `-- ...
|   |   `-- ground_truth/
|   |       |-- aotu/
|   |       `-- ...
|   |-- Aluminum_Ipad/
|   `-- ...
|-- M2AD/
|   |-- meta_unsupervised.json
|   |-- Bird/
|   |   |-- Good/
|   |   |   |-- 000/
|   |   |   |   |-- A000_I01.png
|   |   |   |   `-- ...
|   |   |   `-- ...
|   |   |-- NG/
|   |   |   |-- damage_1_008/
|   |   |   |   |-- A000_I01.png
|   |   |   |   `-- ...
|   |   |   `-- ...
|   |   `-- GT/
|   |       |-- damage_1_008/
|   |       |   |-- A000_mask.png
|   |       |   |-- A000_seg.png
|   |       |   `-- ...
|   |       `-- ...
|   |-- Car/
|   `-- ...
|-- MANTA/
|   |-- agriculture/
|   |-- electronics/
|   |   |-- block_inductor/
|   |   |   |-- train/good/
|   |   |   |   |-- electronics_block_inductor_00001_view0.png
|   |   |   |   `-- ...
|   |   |   |-- test/
|   |   |   |   |-- good/
|   |   |   |   |-- fragmentation/
|   |   |   |   `-- ...
|   |   |   `-- ground_truth/
|   |   |       |-- fragmentation/
|   |   |       `-- ...
|   |   |-- copper_standoff/
|   |   `-- ...
|   |-- groceries/
|   |-- mechanics/
|   `-- medicine/
|-- ReinAD/
|   |-- bearing_1.json
|   |-- bearing_1/
|   |   |-- OK/                  # Normal images (*.png)
|   |   |-- NG/                  # Anomalous images (*.png)
|   |   `-- GT/                  # Corresponding masks (*.png)
|   |-- bearing_2.json
|   |-- bearing_2/
|   `-- ...
|-- Real-IAD-Variety/
|   |-- 2pin_block_plug.json
|   |-- 2pin_block_plug/
|   |   |-- OK/
|   |   |   |-- S0001/            # Normal images (*.png)
|   |   |   `-- ...
|   |   `-- NG/
|   |       |-- Abrasion/
|   |       |   |-- S0001/
|   |       |   |   |-- *.png     # Images and *_mask.png masks
|   |       |   |   `-- ...
|   |       |   `-- ...
|   |       `-- ...
|   |-- 3_adapter.json
|   |-- 3_adapter/
|   `-- ...
|-- mvtec/
|   |-- bottle/
|   |   |-- train/good/
|   |   |-- test/
|   |   |   |-- good/
|   |   |   |-- broken_large/
|   |   |   `-- ...
|   |   `-- ground_truth/
|   |       |-- broken_large/
|   |       `-- ...
|   |-- cable/
|   `-- ...
|-- visa/
|   `-- 1cls/
|       |-- candle/
|       |   |-- train/good/
|       |   |-- test/
|       |   |   |-- good/
|       |   |   `-- bad/
|       |   `-- ground_truth/bad/
|       |-- capsules/
|       `-- ...
|-- real-iad/
|   |-- realiad_512/
|   |   |-- audiojack/
|   |   |   |-- OK/
|   |   |   |   |-- S0001/        # Normal images (*.jpg)
|   |   |   |   `-- ...
|   |   |   `-- NG/
|   |   |       |-- BX/
|   |   |       |   |-- S0001/    # Images (*.jpg) and masks (*.png)
|   |   |       |   `-- ...
|   |   |       `-- ...
|   |   |-- bottle_cap/
|   |   `-- ...
|   `-- realiad_jsons/
|       |-- audiojack.json
|       |-- bottle_cap.json
|       `-- ...
`-- mpdd/
    |-- bracket_black/
    |   |-- train/good/
    |   |-- test/
    |   |   |-- good/
    |   |   |-- hole/
    |   |   `-- scratches/
    |   `-- ground_truth/
    |       |-- hole/
    |       `-- scratches/
    |-- bracket_brown/
    `-- ...
```
We provide several key scripts for data preprocessing and validation in this directory. 
For ImageNet, only imagenet/train/ is used for training. MANTA images are split into individual views;
ReinAD data is extracted into images and masks with per-category JSON files; and VisA uses the reorganized 1cls/ split.

We recognize that data preprocessing can be a tedious, multi-step process. 
We recommend using LLMs or agent-based tools to assist with this process. 
If you encounter any issues you cannot resolve, please open a GitHub issue to contact us.