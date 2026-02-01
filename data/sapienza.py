import os
import torch
from PIL import Image
from functools import partial
from protonets.data.base import EpisodicBatchSampler, CudaTransform
from torchnet.dataset import ListDataset, TransformDataset
from torchnet.transform import compose
from protonets.data.landmark import extract_episode, convert_batch_tensor

SAPIENZA_CACHE = {}

def _preload_all_classes(sap_dir, classes):
    global SAPIENZA_CACHE
    for cls in classes:
        if cls in SAPIENZA_CACHE:
            continue
        root = os.path.join(sap_dir, cls)
        imgs = []
        for rd, _, fnames in os.walk(root):
            for f in fnames:
                if f.lower().endswith(('.jpg','jpeg','png','bmp','tiff')):
                    p = os.path.join(rd, f)
                    img = Image.open(p).convert('RGB')
                    # center-crop to square
                    w, h = img.size
                    m = min(w, h)
                    left = (w - m) // 2
                    top  = (h - m) // 2
                    img = img.crop((left, top, left + m, top + m))
                    imgs.append(img)
        if not imgs:
            raise RuntimeError(f"No images for class {cls}")
        SAPIENZA_CACHE[cls] = imgs

def load_sapienza(opt, sap_dir):
    classes = sorted(
        d for d in os.listdir(sap_dir)
        if os.path.isdir(os.path.join(sap_dir, d))
    )

    _preload_all_classes(sap_dir, classes)

    # few-shot params
    n_way, n_sup, n_q, n_eps = (
        opt['data.test_way'],
        opt['data.test_shot'],
        opt['data.test_query'],
        opt['data.test_episodes']
    )

    def make_dict(cls_name):
        return {'class': cls_name}

    transforms = [
        make_dict,
        lambda d: {'class': d['class'], 'data': SAPIENZA_CACHE[d['class']]},
        lambda d: {
            'class': d['class'],
            'data': [img.resize((128, 128)) for img in d['data']]
        },
        # stack into a single tensor [N, 3, 128, 128]
        convert_batch_tensor,
        # split into support/query
        partial(extract_episode, n_sup, n_q),
    ]

    if opt['data.cuda']:
        transforms.append(CudaTransform())

    transform = compose(transforms)
    ds = TransformDataset(ListDataset(classes), transform)
    sampler = EpisodicBatchSampler(len(ds), n_way, n_eps)

    return torch.utils.data.DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=0,
        pin_memory=False
    )
