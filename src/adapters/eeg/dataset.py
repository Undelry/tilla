"""
dataset.py — BCI IV 2a 用の PyTorch Dataset
"""
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional

class BCIIV2aDataset(Dataset):
    def __init__(self, processed_dir: str, subject: Optional[int] = None,
                 session: Optional[str] = None):
        self.processed_dir = Path(processed_dir)
        files = sorted(self.processed_dir.glob("subject*_*.pt"))
        if subject is not None:
            files = [f for f in files if f.stem.startswith(f"subject{subject:02d}")]
        if session is not None:
            files = [f for f in files if f.stem.endswith(f"_{session}")]
        
        all_X, all_y, all_meta = [], [], []
        for f in files:
            data = torch.load(f, weights_only=False)
            all_X.append(data['X'])
            all_y.append(data['y'])
            n = len(data['y'])
            all_meta.extend([{'subject': data['subject'], 'session': data['session']}] * n)
        
        if not all_X:
            raise FileNotFoundError(f"No data in {processed_dir} (subject={subject}, session={session})")
        
        self.X = torch.cat(all_X, dim=0)
        self.y = torch.cat(all_y, dim=0)
        self.meta = all_meta
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
