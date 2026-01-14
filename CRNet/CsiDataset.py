import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torchvision
import os
import pickle

def DFT_matrix(N):
    n = np.arange(N)
    k = n.reshape((N, 1))
    F = (1/np.sqrt(N)) * np.exp(-2j * np.pi * k * n / N)
    return F

class CsiNetDataset(Dataset):
    def __init__(self, base_dir1='datanpy', base_dir2='datacenter', base_dir3='datadelay1', 
                 scene_range=range(1, 21), pos_range=range(1, 2001)):
        self.base_dir1 = base_dir1
        self.base_dir2 = base_dir2
        self.base_dir3 = base_dir3
        self.file_paths = []
        self.angle_prior_paths = []
        self.delay_prior_paths = []
        self.labels = []
        
        # Collect all valid data file paths
        for scene_id in scene_range:
            scene_dir1 = os.path.join(base_dir1, f'scene{scene_id}')
            scene_dir2 = os.path.join(base_dir2, f'scene{scene_id}')
            scene_dir3 = os.path.join(base_dir3, f'scene{scene_id}')
            
            if not os.path.exists(scene_dir1):
                print(f"Warning: Scene directory {scene_dir1} does not exist, skipping")
                continue
                
            for pos_id in pos_range:
                npy_file = f'channel_data_pos{pos_id:04d}.npy'
                npy_path = os.path.join(scene_dir1, npy_file)
                
                angle_file = f'h_dft_center_pos{pos_id:04d}.npy'
                angle_path = os.path.join(scene_dir2, angle_file)
                
                delay_file = f'h_delay_pos{pos_id:04d}.npy'
                delay_path = os.path.join(scene_dir3, delay_file)
                
                # Only add if all three files exist
                if os.path.exists(npy_path) and os.path.exists(angle_path) and os.path.exists(delay_path):
                    self.file_paths.append(npy_path)
                    self.angle_prior_paths.append(angle_path)
                    self.delay_prior_paths.append(delay_path)
                    self.labels.append({'scene_id': scene_id, 'pos_id': pos_id})

        print(f"Found {len(self.file_paths)} valid data files")
    
    def __len__(self):
        return len(self.file_paths)
    
    def __getitem__(self, idx):
        # Load H matrix
        data1 = np.load(self.file_paths[idx], mmap_mode='r')
        real_part = np.real(data1)
        imag_part = np.imag(data1)
        data_tensor = np.stack([real_part, imag_part], axis=0)
        data_tensor1 = torch.FloatTensor(data_tensor)
        
        # Load angle prior
        h_angle_normalized = torch.FloatTensor(np.load(self.angle_prior_paths[idx], mmap_mode='r'))
        
        # Load delay prior
        h_delay_normalized = torch.FloatTensor(np.load(self.delay_prior_paths[idx], mmap_mode='r'))
        
        return (data_tensor1, h_angle_normalized, h_delay_normalized)