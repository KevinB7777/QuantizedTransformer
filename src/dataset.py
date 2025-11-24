import torch
from torch.utils.data import Dataset

class CharDatatset(Dataset):
    def __init__(self, text_path, block_size=64):
        with open(text_path, 'r', encoding='utf-8') as f:
            text = f.read()

        chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in self.stoi.items()}
        self.vocab_size = len(chars)
        self.block_size = block_size

        data = torch.tensor([self.stoi[ch] for ch in text], dtype = torch.long)
        self.data = data

    def __len__(self):
        return len(self.data) - self.block_size
    
    def __getitem__(self, idx):
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1: idx + 1 + self.block_size]
        return x, y
    