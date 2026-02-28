#!/usr/bin/env python3
"""
preprocess_bci_iv_2a.py — BCI Competition IV 2a データの前処理パイプライン

入力: data/bci_iv_2a/raw/A0{1-9}{T,E}.mat
出力: data/bci_iv_2a/processed/subject{01-09}_{T,E}.pt
"""
import numpy as np
import scipy.io as sio
import scipy.signal as signal
import torch
from pathlib import Path

RAW_DIR = Path("data/bci_iv_2a/raw")
PROCESSED_DIR = Path("data/bci_iv_2a/processed")
FS = 250
BANDPASS_LOW = 4.0
BANDPASS_HIGH = 38.0
FILTER_ORDER = 5
TRIAL_START_S = 2.0   # cue onset後の開始 (s)
TRIAL_END_S = 6.0     # cue onset後の終了 (s)
N_EEG_CH = 22

def load_mat_session(filepath):
    mat = sio.loadmat(str(filepath), struct_as_record=False, squeeze_me=True)
    trials_X, trials_y, trials_art = [], [], []
    
    for run_data in mat['data']:
        if not hasattr(run_data, 'trial') or np.asarray(run_data.trial).size == 0:
            continue
        if not hasattr(run_data, 'y') or np.asarray(run_data.y).size == 0:
            continue
        
        raw = run_data.X[:, :N_EEG_CH]
        labels = np.atleast_1d(run_data.y)
        starts = np.atleast_1d(run_data.trial)
        arts = np.atleast_1d(run_data.artifacts) if hasattr(run_data, 'artifacts') else np.zeros(len(labels))
        
        b, a = signal.butter(FILTER_ORDER, [BANDPASS_LOW, BANDPASS_HIGH], btype='band', fs=FS)
        filtered = signal.filtfilt(b, a, raw, axis=0)
        
        offset = int(TRIAL_START_S * FS)
        length = int((TRIAL_END_S - TRIAL_START_S) * FS)
        
        for i, start in enumerate(starts):
            s = int(start) + offset
            e = s + length
            if e > len(filtered):
                continue
            trial = filtered[s:e, :].T  # (22, 1000)
            mu = trial.mean(axis=1, keepdims=True)
            std = trial.std(axis=1, keepdims=True)
            std[std < 1e-8] = 1.0
            trial = (trial - mu) / std
            
            trials_X.append(trial)
            trials_y.append(int(labels[i]) - 1)
            trials_art.append(int(arts[i]) if i < len(arts) else 0)
    
    return np.stack(trials_X), np.array(trials_y), np.array(trials_art)

def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    for subj in range(1, 10):
        for sess in ['T', 'E']:
            fn = f"A0{subj}{sess}.mat"
            fp = RAW_DIR / fn
            if not fp.exists():
                print(f"  Skip: {fn} not found")
                continue
            
            X, y, art = load_mat_session(fp)
            clean = art == 0
            n_total, n_clean = len(y), clean.sum()
            
            data = {
                'X': torch.tensor(X[clean], dtype=torch.float32),
                'y': torch.tensor(y[clean], dtype=torch.long),
                'subject': subj, 'session': sess,
                'n_total': n_total, 'n_clean': int(n_clean),
            }
            out = PROCESSED_DIR / f"subject{subj:02d}_{sess}.pt"
            torch.save(data, out)
            print(f"  {fn} → {out.name} ({n_clean}/{n_total} clean)")
    
    print("Done.")

if __name__ == "__main__":
    main()
