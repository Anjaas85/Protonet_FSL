import torch
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from protonets.models.utils import euclidean_dist

def plot_tsne(model, sample, class_names=None, device=None,
              perplexity=30, n_iter=1000, figsize=(8,8),
              show_images=False, zoom=0.3, save_path=None,
              spacing=1):
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    xs, xq = sample['xs'], sample['xq']
    n_way, n_sup = xs.shape[:2]
    n_q = xq.shape[1]

    class_names = [f"P{i}" for i in range(n_way)]
    support_colors = ['#1f77b4', '#ff7f0e', '#9467bd', '#4a744d']
    if len(support_colors) < n_way:
        cmap = plt.cm.get_cmap('tab10', n_way)
        support_colors = [cmap(i) for i in range(n_way)]

    # flatten inputs
    sup_flat = xs.reshape(n_way * n_sup, *xs.shape[2:]).to(device)
    qry_flat = xq.reshape(n_way * n_q,   *xq.shape[2:]).to(device)
    all_inputs = torch.cat([sup_flat, qry_flat], dim=0)

    # encode
    with torch.no_grad():
        Z = model.encoder(all_inputs).cpu().numpy()

    # slice features for prototypes
    Z_sup = Z[: n_way * n_sup]
    Z_qry = Z[n_way * n_sup :]

    # predictions
    z_dim    = Z_sup.shape[1]
    z_protos = Z_sup.reshape(n_way, n_sup, z_dim).mean(axis=1)
    true_labels = np.repeat(np.arange(n_way), n_q)
    dists_hd = euclidean_dist(
        torch.from_numpy(Z_qry).float(),
        torch.from_numpy(z_protos).float()
    )
    pred_labels = dists_hd.argmin(dim=1).cpu().numpy()

    # plot
    coords = TSNE(n_components=2,
                  perplexity=perplexity,
                  init='pca',
                  max_iter=n_iter,
                  random_state=0).fit_transform(Z)
    coords *= spacing
    coords_sup = coords[: n_way * n_sup]
    coords_qry = coords[n_way * n_sup :]
    proto_coords = np.stack([
        coords_sup[i*n_sup:(i+1)*n_sup].mean(axis=0)
        for i in range(n_way)
    ])
    fig, ax = plt.subplots(figsize=figsize)

    if show_images:
        imgs = np.concatenate([sup_flat.cpu().numpy(), qry_flat.cpu().numpy()], axis=0)
        imgs = imgs.transpose(0,2,3,1)

        # support images
        for i, (x, y) in enumerate(coords_sup):
            cls = i // n_sup
            ab = AnnotationBbox(
                OffsetImage(imgs[i], zoom=zoom),
                (x, y), frameon=True, pad=0.1,
                bboxprops=dict(edgecolor=support_colors[cls], linewidth=1.8)
            )
            ax.add_artist(ab)

        # query 
        for k, (x, y) in enumerate(coords_qry):
            idx = n_way * n_sup + k
            true = true_labels[k]; pred = pred_labels[k]
            if true != pred:
                frameon = True; bboxprops = dict(edgecolor='r', linewidth=1)
            else:
                frameon = False; bboxprops = None
            ab = AnnotationBbox(
                OffsetImage(imgs[idx], zoom=zoom),
                (x, y), frameon=frameon, pad=0.1,
                bboxprops=bboxprops
            )
            ax.add_artist(ab)
            if true != pred:
                cx, cy = proto_coords[true]
                ax.annotate("", xy=(cx, cy), xytext=(x, y),
                            arrowprops=dict(arrowstyle='->', color='r', linewidth=0.75),
                            zorder=6)

        # prototype centers 
        for i, (px, py) in enumerate(proto_coords):
            ax.scatter(px, py, s=200, c=support_colors[i], marker='o', zorder=5)
            ax.annotate(class_names[i], xy=(px, py),
                        xytext=(px + spacing * 0.5, py + spacing * 0.5),
                        arrowprops=dict(arrowstyle='->', color='k', linewidth=1),
                        fontsize=12, weight='bold')

        x_min, x_max = coords[:,0].min(), coords[:,0].max()
        y_min, y_max = coords[:,1].min(), coords[:,1].max()
        pad_x = (x_max - x_min) * 0.05; pad_y = (y_max - y_min) * 0.05
        ax.set_xlim(x_min - pad_x, x_max + pad_x)
        ax.set_ylim(y_min - pad_y, y_max + pad_y)
        ax.set_aspect('equal', 'box'); ax.axis('off')

    else:
        # scatter support 
        for i in range(n_way):
            sup_idx = slice(i*n_sup, (i+1)*n_sup)
            qry_idx = np.where(true_labels==i)[0] + n_way*n_sup
            ax.scatter(coords[sup_idx,0], coords[sup_idx,1],
                       marker='o', s=80, facecolor=support_colors[i],
                       edgecolor='k', linewidth=1.5,
                       label=f"{class_names[i]} support")
            ax.scatter(coords[qry_idx,0], coords[qry_idx,1],
                       marker='x', s=60, color=support_colors[i],
                       label=f"{class_names[i]} query")
        # prototype centers 
        for i, (px, py) in enumerate(proto_coords):
            ax.scatter(px, py, marker='o', s=200, c=support_colors[i],
                       label=f"{class_names[i]} prototype")
        ax.legend(bbox_to_anchor=(1.05,1), loc='upper left')
        ax.set_xticks([]); ax.set_yticks([])

    ax.set_title("t-SNE of support vs query embeddings", pad=15)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
