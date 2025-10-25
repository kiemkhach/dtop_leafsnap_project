
import os, glob, random
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

IMG_EXTS = ('.png','.jpg','.jpeg','.bmp','.tif','.tiff')

class MultiSizeChoice:
    def __init__(self, sizes):
        self.sizes = sizes
    def __call__(self, img):
        # placeholder; choice is consumed by later ops if needed
        self.chosen = random.choice(self.sizes)
        return img

def make_train_transform(sizes):
    return T.Compose([
        MultiSizeChoice(sizes),
        T.Resize(256),
        T.RandomResizedCrop(224, scale=(0.8,1.0), ratio=(0.95,1.05)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.1,0.1,0.1,0.05),
        T.ToTensor(),
        T.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)),
    ])

def make_eval_transform(size=224):
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)),
    ])

class FolderDataset(Dataset):
    def __init__(self, root, split='train', img_sizes=(192,224,256,288), augment=True):
        super().__init__()
        self.root = os.path.join(root, split)
        assert os.path.isdir(self.root), f'Not found: {self.root}'
        classes = sorted([d for d in os.listdir(self.root) if os.path.isdir(os.path.join(self.root, d))])
        self.class_to_idx = {c:i for i,c in enumerate(classes)}
        self.samples = []
        for c in classes:
            cdir = os.path.join(self.root, c)
            for p in glob.glob(os.path.join(cdir, '*')):
                if p.lower().endswith(IMG_EXTS):
                    self.samples.append((p, self.class_to_idx[c]))
        self.augment = augment and (split=='train')
        self.tf = make_train_transform(img_sizes) if self.augment else make_eval_transform(224)

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        x = self.tf(img)
        return x, label, path
