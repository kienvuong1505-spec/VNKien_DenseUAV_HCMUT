# -*- coding: utf-8 -*-
"""Windows/CPU-compatible Demo for DenseUAV (replaces legacy Linux cp / .cuda() script).

Example:
    python tool/visual/demo.py \
        --query_index 77 \
        --features results/M4/pytorch_result_1.mat \
        --test_dir "/path/to/DenseUAV/test" \
        --config "/path/to/DenseUAV/Dense_GPS_ALL.txt"
"""
import argparse
import os
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch
from torchvision import datasets


def main():
    parser = argparse.ArgumentParser(description='DenseUAV Retrieval Demo (Windows/CPU compatible)')
    parser.add_argument('--query_index', default=77, type=int, help='test_image_index')
    parser.add_argument('--features', default='results/M4/pytorch_result_1.mat', type=str,
                        help='path to pytorch_result_1.mat')
    parser.add_argument('--test_dir', default='../DenseUAV_data/DenseUAV/test', type=str, help='./test_data')
    parser.add_argument('--config', default='../DenseUAV_data/DenseUAV/Dense_GPS_ALL.txt', type=str,
                        help='Dense_GPS_ALL.txt')
    parser.add_argument('--out_dir', default='image_show', type=str, help='output folder')
    opts = parser.parse_args()

    config_dict = {}
    with open(opts.config, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            cls_id = parts[0].replace('\\', '/').split('/')[-2]
            config_dict[cls_id] = [
                float(parts[1].lstrip('EWew')),
                float(parts[2].lstrip('NSns')),
            ]

    gallery_name = 'gallery_satellite'
    query_name = 'query_drone'
    image_datasets = {
        x: datasets.ImageFolder(os.path.join(opts.test_dir, x))
        for x in [gallery_name, query_name]
    }

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    result = scipy.io.loadmat(opts.features)
    query_feature = torch.FloatTensor(result['query_f']).to(device)
    query_label = result['query_label'].reshape(-1)
    gallery_feature = torch.FloatTensor(result['gallery_f']).to(device)
    gallery_label = result['gallery_label'].reshape(-1)

    # L2 normalize for exact cosine similarity
    query_feature = torch.nn.functional.normalize(query_feature, dim=1)
    gallery_feature = torch.nn.functional.normalize(gallery_feature, dim=1)

    def sort_img(qf, gf, gl):
        score = torch.mv(gf, qf).cpu().numpy()
        index = np.argsort(score)[::-1]
        junk_index = np.argwhere(gl == -1).reshape(-1)
        if len(junk_index) > 0:
            mask = np.isin(index, junk_index, invert=True)
            index = index[mask]
        return index, score

    i = opts.query_index
    index, score = sort_img(query_feature[i], gallery_feature, gallery_label)

    query_path, _ = image_datasets[query_name].imgs[i]
    q_label = int(query_label[i])
    label6num = os.path.basename(os.path.dirname(query_path))
    x_q, y_q = config_dict[label6num]
    print('Query:', query_path, '| GPS:', (x_q, y_q))

    save_folder = os.path.join(opts.out_dir, '%02d' % opts.query_index)
    os.makedirs(save_folder, exist_ok=True)
    shutil.copy2(query_path, os.path.join(save_folder, 'query.jpg'))

    fig = plt.figure(figsize=(16, 4))
    ax = plt.subplot(1, 11, 1)
    ax.axis('off')
    ax.imshow(plt.imread(query_path))
    ax.set_title('Query\nx:{:.6f}\ny:{:.6f}'.format(x_q, y_q), color='blue', fontsize=6)

    print('Top 10 gallery results:')
    for rank_i in range(10):
        idx = int(index[rank_i])
        img_path, _ = image_datasets[gallery_name].imgs[idx]
        g_label = int(gallery_label[idx])
        labelg6num = os.path.basename(os.path.dirname(img_path))
        x_g, y_g = config_dict[labelg6num]
        shutil.copy2(img_path, os.path.join(save_folder, 's%02d.tif' % rank_i))

        ax = plt.subplot(1, 11, rank_i + 2)
        ax.axis('off')
        ax.imshow(plt.imread(img_path))
        color = 'green' if g_label == q_label else 'red'
        ax.set_title('#{} ({:.3f})\nx:{:.6f}\ny:{:.6f}'.format(rank_i + 1, score[idx], x_g, y_g),
                     color=color, fontsize=6)
        print('  #{:2d} | label={} | sim={:.4f} | {}'.format(rank_i + 1, g_label, score[idx], img_path))

    out_png = os.path.join(save_folder, 'show.png')
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('Saved visualization to:', out_png)


if __name__ == '__main__':
    main()
