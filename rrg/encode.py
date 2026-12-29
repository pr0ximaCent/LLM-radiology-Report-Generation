"""Run the three frozen encoders once and keep the results on disk."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class TextEncoder:
    """MPNet sentence embeddings, unit length, remembered between calls."""

    def __init__(self, name):
        from sentence_transformers import SentenceTransformer
        self.model, self.cache = SentenceTransformer(name, device=device()), {}

    def __call__(self, phrases):
        new = [p for p in dict.fromkeys(phrases) if p not in self.cache]
        if new:
            vectors = self.model.encode(new, batch_size=256, convert_to_numpy=True, normalize_embeddings=True)
            self.cache.update(zip(new, vectors.astype("float32")))
        return np.stack([self.cache[p] for p in phrases])


class BiomedCLIP:
    """Image and text embeddings in one shared space, unit length. Texts are remembered between calls."""

    def __init__(self, name):
        import open_clip
        self.cache = {}
        self.model, _, self.prepare = open_clip.create_model_and_transforms(name)
        self.tokenizer = open_clip.get_tokenizer(name)
        self.model = self.model.to(device()).eval()

    @torch.no_grad()
    def images(self, pictures):
        batch = torch.stack([self.prepare(p) for p in pictures]).to(device())
        return F.normalize(self.model.encode_image(batch), dim=-1).cpu().numpy()

    @torch.no_grad()
    def texts(self, texts, batch=64):
        new = [t for t in dict.fromkeys(texts) if t not in self.cache]
        for i in range(0, len(new), batch):
            part = new[i:i + batch]
            vectors = F.normalize(self.model.encode_text(self.tokenizer(part).to(device())), dim=-1)
            self.cache.update(zip(part, vectors.cpu().numpy()))
        return np.stack([self.cache[t] for t in texts])


class RadDino:
    """One summary vector per image plus a grid of patch vectors."""

    def __init__(self, name, grid=14):
        from transformers import AutoImageProcessor, AutoModel
        self.processor = AutoImageProcessor.from_pretrained(name)
        self.model, self.grid = AutoModel.from_pretrained(name).to(device()).eval(), grid

    @torch.no_grad()
    def __call__(self, pictures):
        out = self.model(**self.processor(images=pictures, return_tensors="pt").to(device()))
        patches = out.last_hidden_state[:, 1:]
        b, n, d = patches.shape
        side = int(n**0.5)
        patches = F.interpolate(patches.transpose(1, 2).reshape(b, d, side, side), size=(self.grid,) * 2,
                                mode="bilinear", align_corners=False)
        return (F.normalize(out.pooler_output, dim=-1).cpu().numpy(),
                patches.flatten(2).transpose(1, 2).half().cpu().numpy())


def encode_images(paths, cfg, folder):
    """Return BiomedCLIP vectors, RAD-DINO vectors and RAD-DINO patches. Reused if saved."""
    files = [Path(folder) / f"{n}.npy" for n in ("biomedclip", "raddino", "patches")]
    if all(f.exists() for f in files):
        saved = [np.load(f, mmap_mode="r") for f in files]
        if all(len(s) == len(paths) for s in saved):
            return saved
    clip, dino, parts = BiomedCLIP(cfg.biomedclip), RadDino(cfg.raddino, cfg.patch_grid), ([], [], [])
    for i in range(0, len(paths), cfg.image_batch):
        pictures = [Image.open(p).convert("RGB") for p in paths[i:i + cfg.image_batch]]
        for part, value in zip(parts, (clip.images(pictures), *dino(pictures))):
            part.append(value)
        print(f"  encoded {min(i + cfg.image_batch, len(paths))}/{len(paths)}")
    arrays = [np.concatenate(p) for p in parts]
    Path(folder).mkdir(parents=True, exist_ok=True)
    for f, a in zip(files, arrays):
        np.save(f, a)
    return arrays
