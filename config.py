from dataclasses import dataclass

@dataclass
class CFG:
    image_sizes = (192, 224, 256, 288)  # square, multiples of 16
    patch = 16
    k_last = 6
    embed_dim = 1536
    batch_size = 32
    epochs = 30
    lr = 2e-4
    weight_decay = 1e-4
    device = 'cuda'
    num_workers = 4
    margin = 0.2
    dpe = True
    save_dir = 'runs'
