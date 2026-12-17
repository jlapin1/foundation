from .base_task import Task
import torch
import numpy as np

class PepMS2(Task):
    def __init__(self, binsz=0.1, mzlims=[0, 2000], **kwargs):
        super().__init__('both')
        self.binsz = binsz
        self.mzlims = mzlims
        self.totbins = int(np.floor((mzlims[1] - mzlims[0]) / binsz))
        self.bin_edges = torch.linspace(mzlims[0], mzlims[1], self.totbins)
        self.bin_centers = self.bin_edges[:-1] + binsz / 2.0

    def inptarg(self, batch):
        inp = {
            'intseq': batch['intseq'],
            'charge': batch['charge'],
        }

        masses = batch['mz']
        intensities = batch['ab']
        
        # Filter data to only inside m/z range
        mask = (masses > self.mzlims[0]) & (masses < self.mzlims[1])
        masses[mask==False] = 0
        intensities[mask==False] = 0
        
        bin_indices = torch.bucketize(masses, self.bin_edges.to(masses.device))
        bin_indices = torch.clamp(bin_indices, 0, self.totbins-1)

        sum_intensities = torch.zeros(masses.shape[0], self.totbins, device=masses.device, dtype=masses.dtype)
        counts = torch.zeros(masses.shape[0], self.totbins, device=masses.device, dtype=masses.dtype)

        sum_intensities.scatter_add_(1, bin_indices, intensities)
        counts.scatter_add_(1, bin_indices, torch.ones_like(intensities))

        avg_intensities = torch.where(counts>0, sum_intensities / counts, 0.0)
        avg_intensities = avg_intensities / avg_intensities.max(1, keepdims=True)[0]
        
        self.target = avg_intensities

        return inp

    def loss(self, prediction):
        spectrum = prediction.sigmoid().mean(1)
        loss = -(self.target*spectrum).sum(1) / self.target.norm(dim=1) / spectrum.norm(dim=1)
        self.saved_loss = (-loss).mean().item()
        return loss

    def log_dict(self):
        return {
            "CS": self.saved_loss,
        }

