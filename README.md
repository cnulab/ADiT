<h1 align="center">ADiT: Lightweight Backbone for Visual Anomaly Detection (AAAI-27)</h1>
  
  
<div align="center" style="display: flex; justify-content: center; flex-wrap: wrap;">
  <a href=''><img src='https://img.shields.io/badge/arXiv-Paper-red'></a>&ensp; 
  <a href='https://huggingface.co/XimiaoZhang/ADiT-Base'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20HF-Models-blue'></a>&ensp;
  <a href='LICENSE'><img src='https://img.shields.io/badge/License-Apache2.0-yellow'></a>&ensp; 
</div>
  
We introduce the ADiT family, a collection of lightweight Transformer backbones tailored for 
visual anomaly detection (VAD). ADiT models are trained on over two million images spanning natural 
and industrial domains with a VAD-specific supervision objective, enabling them to match the performance of 
SOTA large-scale general-purpose backbones, such as DINOv3, with only **one-tenth the parameters**, 
while processing 512 × 512 images at over 100 FPS. ADiT is well suited for edge deployment in VAD applications 
that require compact models and efficient inference. If you work in this field, we invite you to read our paper 
for further technical details.

<div align="center">  

<img src="assets/ADiT.png" width="880"/> 
  
</div>  

## 🦁 Model Zoo
    
| Model Name | Params | Channels | MVTec-AD I-AUC | MVTec-AD P-AP | MVTec-AD PRO |                      Download                       |
|:-----------|:------:|:--------:|:-------------:|:------------:|:-----------:|:---------------------------------------------------:|
| ADiT-Small | 3.12M | 144 | 98.9 | 74.1 | 96.2 | [adit_small.pt (12.3 MB)](adit_ckpts/adit_small.pt) |
| ADiT-Base  | 5.49M | 192 | 99.2 | 74.6 | 96.2 |  [adit_base.pt (21.5 MB)](adit_ckpts/adit_base.pt)  |
| ADiT-Large | 9.68M | 256 | **99.3** | **75.8** | **96.6** | [adit_large.pt (37.9 MB)](adit_ckpts/adit_large.pt) |

## 🔍 Anomaly Detection with ADiT
To run inference, first clone the repository and install `requirements.txt`.

```
$ git clone https://github.com/cnulab/ADiT.git
$ cd ADiT
$ pip install -r requirements.txt
```
Download the [MVTec-AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) dataset and place it in the `data` directory:
```angular2html
  |--data                       
      |--mvtec
          |--bottle
            |--ground_truth
            |--test
            |--train
          |--cable
          |--...
```

We provide two types of anomaly detectors for ADiT: *Retrieval-based* and *Reconstruction-based*.

**For single-class retrieval:**
```bash
python run_retrieve_seq.py \
    --data_root data \
    --dataset_name mvtec \
    --model adit/adit_base \
    --checkpoint adit_ckpts/adit_base.pt
```

**For multi-class retrieval:**
```bash
python run_retrieve_uni.py \
    --data_root data \
    --dataset_name mvtec \
    --model adit/adit_base \
    --checkpoint adit_ckpts/adit_base.pt
```

**For few-shot retrieval:**
```bash
python run_retrieve_few.py \
    --data_root data \
    --dataset_name mvtec \
    --model adit/adit_large \
    --checkpoint adit_ckpts/adit_large.pt \
    --k_shot 4
```

**For multi-class reconstruction:**
```bash
python run_recon_uni.py \
    --data_root data \
    --dataset_name mvtec \
    --model adit/adit_large \
    --checkpoint adit_ckpts/adit_large.pt 
```

**For single-class reconstruction:**
```bash
python run_recon_seq.py \
    --data_root data \
    --dataset_name mvtec \
    --model adit/adit_large \
    --checkpoint adit_ckpts/adit_large.pt 
```
## 🤗 Loading ADiT from Hugging Face
Set `--use_huggingface true` to load ADiT weights from Hugging Face:
```bash
python run_retrieve_seq.py \
    --data_root data \
    --dataset_name mvtec \
    --model adit/adit_base \
    --use_huggingface true
```
The following script shows how to extract features from Hugging Face:
```python
import argparse
import torch
from PIL import Image
from torchvision import transforms
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from models import get_model


checkpoint = hf_hub_download(
    repo_id="XimiaoZhang/ADiT-Base", filename="model.safetensors",
)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = get_model("adit/adit_base")
model.load_state_dict(load_file(checkpoint), strict=True)
model = model.to(device).eval()
transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

with Image.open("assets/ADiT.png") as image:
    x = transform(image.convert("RGB")).unsqueeze(0).to(device)
with torch.inference_mode():
    features = model.forward_features(x)

print("Global features:", tuple(features["x_norm_clstoken"].shape))
print("Patch features:", tuple(features["x_norm_patchtokens"].shape))

intermediate_layers = (2, 5, 8, 11)
with torch.inference_mode():
    feature_maps = model.get_intermediate_layers(
        x, n=intermediate_layers, reshape=True, return_class_token=True
    )

for layer_id, (patch_tok, cls_tok) in zip(intermediate_layers, feature_maps):
    print("Layer Id:", layer_id, "Patch Token Shape:", tuple(patch_tok.shape), "CLS Token Shape:", tuple(cls_tok.shape))
```


## 🛠️ Custom Fine-Tuning of ADiT

ADiT supports domain-specific fine-tuning, such as adapting to a particular industrial product. 
The key settings are provided in `configs/custom_finetune.yaml`:
```yaml
model: adit/adit_base
checkpoint: adit_ckpts/adit_base_with_heads.pt
```
`model` specifies the model variant to fine-tune, while `checkpoint` points to our pretrained weights, 
including the projection heads, located in the `adit_ckpts` directory.

Request [DINOv3](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) weights, and download:
- DINOv3-B/16 (dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth)

Place it in the `teacher_ckpts` directory.

There are two ways to organize your dataset for fine-tuning:
1. Arrange your custom data in the MVTec dataset format and configure it in `custom_finetune.yaml` as follows:
```yaml
datasets:
  # Option 1: a dataset organized in the MVTec directory format.
  - name: mvtec
    root: your_dataset_path
```
2. Use a JSONL file to specify image and mask paths, with one sample per line. Samples with a mask field are treated as anomalous; those without it are treated as normal. See `data/example.jsonl` for an example, and configure `custom_finetune.yaml` as follows:
```yaml
datasets:
  # Option 2: replace the entry above with a JSONL index (one object per line).
  - name: jsonl
    root: data/example.jsonl

```

Run custom fine-tuning:

```bash
python run_train.py \
    --config configs/custom_finetune.yaml
```
Export the Model:
```bash
python export_model.py \
    --src_ckpt output_custom_finetune/exported_models/your_model_name.pt \
    --dst_ckpt adit_base.pt
```

## 🏋️ Training ADiT from Scratch
To retrain ADiT, first prepare the training data by following the instructions in the [README](data/README.md).

Request [DINOv3](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) weights, and download:
- DINOv3-B/16 (dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth)

Place it in the `teacher_ckpts` directory.

Pretrain ADiT:
```bash
python run_train.py \
    --model adit/adit_base \
    --config configs/pretrain.yaml
```

Finetune ADiT:
```bash
python run_train.py \
    --model adit/adit_base \
    --checkpoint output_pretrain/exported_models/your_model_name.pt \
    --config configs/finetune.yaml
```

Export the Model:
```bash
python export_model.py \
    --src_ckpt output_finetune/exported_models/your_model_name.pt \
    --dst_ckpt adit_base.pt
```

## 💌 Acknowledgement  
  
If you encounter any issues during usage, feel free to open an `issue` and reach out to us.   
  
If you find it useful, consider giving us a ⭐, we’d really appreciate it!
  
## 📌 Citation  
```
Coming soon.
```
