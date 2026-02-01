import os
import glob
from functools import partial
#aa
import numpy as np
from PIL import Image

import torch
from torchvision import transforms as T
from torchnet.dataset import ListDataset, TransformDataset
from torchnet.transform import compose

from protonets.data.base import convert_dict, CudaTransform, EpisodicBatchSampler, SequentialBatchSampler

# dataset path
LANDMARK_DATA_DIR = None  

LANDMARK_CACHE = {}


augmentation_transforms = T.Compose([
    T.RandomResizedCrop(128, scale=(0.8, 1.0)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(degrees=15),
    T.ColorJitter(brightness=0.1, contrast=0.1),
])

def load_image_path(key, out_field, d):
    d[out_field] = Image.open(d[key]).convert("RGB")
    return d

def convert_tensor(key, d):
    d[key] = T.ToTensor()(d[key])
    return d


def resize_image(key, height, width, d):
    d[key] = d[key].resize((width, height))
    return d

def center_crop_min_side(key,d):
    width, height = d[key].size  
    min_side = min(width, height)
    left = (width - min_side) // 2
    top = (height - min_side) // 2
    right = left + min_side
    bottom = top + min_side
    d[key] = d[key].crop((left, top, right, bottom))
    return d

def augment_image(key, d):
    d[key] = augmentation_transforms(d[key])
    return d


def load_class_images(d):
    if d['class'] not in LANDMARK_CACHE:
        image_dir = os.path.join(LANDMARK_DATA_DIR, 'data', d['class'])
        image_paths = sorted(glob.glob(os.path.join(image_dir, '*')))

        image_ds = TransformDataset(ListDataset(image_paths),
            compose([
                partial(convert_dict, 'file_name'),
                partial(load_image_path, 'file_name', 'data'),
                partial(center_crop_min_side, 'data') 
         
            ])
        )

        loader = torch.utils.data.DataLoader(
            image_ds,
            batch_size=len(image_ds),
            shuffle=False,
            collate_fn=lambda batch: {
            k: [d[k] for d in batch]
            for k in batch[0]
            }
        )

        for sample in loader:
            LANDMARK_CACHE[d['class']] = sample['data']
            break

    return { 'class': d['class'], 'data': LANDMARK_CACHE[d['class']] }

def extract_episode(n_support, n_query, d):
    n_examples = d['data'].size(0)

    if n_query == -1:
        n_query = n_examples - n_support

    example_inds = torch.randperm(n_examples)[:(n_support + n_query)]
    support_inds = example_inds[:n_support]
    query_inds = example_inds[n_support:]

    xs = d['data'][support_inds]
    xq = d['data'][query_inds]

    return {
        'class': d['class'],
        'xs': xs,
        'xq': xq
    }

def augment_batch(d):
    d['data'] = [augmentation_transforms(img) for img in d['data']]
    return d

def convert_batch_tensor(d):
    d['data'] = torch.stack([T.ToTensor()(img) for img in d['data']])
    return d

def load(opt, splits):
    global LANDMARK_DATA_DIR
    LANDMARK_DATA_DIR = opt['data.root'] 
    split_dir = os.path.join(LANDMARK_DATA_DIR, 'splits')

    ret = {}
    for split in splits:
        n_way = opt['data.test_way'] if split in ['val', 'test'] and opt['data.test_way'] != 0 else opt['data.way']
        n_support = opt['data.test_shot'] if split in ['val', 'test'] and opt['data.test_shot'] != 0 else opt['data.shot']
        n_query = opt['data.test_query'] if split in ['val', 'test'] and opt['data.test_query'] != 0 else opt['data.query']
        n_episodes = opt['data.test_episodes'] if split in ['val', 'test'] else opt['data.train_episodes']

        transforms = [
            partial(convert_dict, 'class'),
            load_class_images,              
            augment_batch,                  
            convert_batch_tensor,
            partial(extract_episode, n_support, n_query),  
        ]
        if opt['data.cuda']:
            transforms.append(CudaTransform())

        transforms = compose(transforms)

        class_names = []
        with open(os.path.join(split_dir, f"{split}.txt"), 'r') as f:
            class_names = [line.strip() for line in f.readlines() if line.strip()]

        ds = TransformDataset(ListDataset(class_names), transforms)

        if opt['data.sequential']:
            sampler = SequentialBatchSampler(len(ds))
        else:
            sampler = EpisodicBatchSampler(len(ds), n_way, n_episodes)

        ret[split] = torch.utils.data.DataLoader(ds, batch_sampler=sampler, num_workers=0)

    return ret
