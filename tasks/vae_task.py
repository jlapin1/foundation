from .base_task import Task, MzAbInp, custom_sampler, peak_sampling
import torch
import numpy as np
from utils import compute_embedding_variance_metrics

local_custom_sampler = lambda ab, alpha: torch.where(ab==0, 0, peak_sampling(ab, alpha))

class VAE(Task):
    def __init__(self, binsz=0.1, mzlims=[0, 2000], kl_weight=1.0, subsample_rate=0, alpha=0.5):
        super().__init__('both')
        self.binsz = binsz
        self.mzlims = mzlims
        self.totbins = int(np.floor((mzlims[1] - mzlims[0]) / binsz))
        self.bin_edges = torch.linspace(mzlims[0], mzlims[1], self.totbins)
        self.bin_centers = self.bin_edges[:-1] + binsz / 2.0
        self.kl_weight = kl_weight
        self.subsample_rate = subsample_rate
        self.alpha = alpha
        self.step = 0
    
    def subsample(self, batch, alpha):
        device = batch['mz'].device
        
        # How many peaks should we keep
        keep_amount = (batch['length']*self.subsample_rate).round().int()
        max_seq_length = keep_amount.max()

        # Index array
        array = torch.arange(
            batch['ab'].shape[1], device=device
        )[None].tile([batch['ab'].shape[0], 1])
        
        # Sample
        sample = local_custom_sampler(batch['ab'], alpha)
        # but don't select any non-peaks
        sample[array>=batch['length'][:,None]] = 0
        # Sort top sampled peaks
        a = sample.argsort(dim=1, descending=True)
        
        # Get new subsampled spectra, sorted by m/z
        sampled_mzs = batch['mz'].gather(1, a)
        sampled_intensities = batch['ab'].gather(1, a)
        dont_keep_bool_array = torch.where(array >= keep_amount[:,None])
        sampled_mzs[dont_keep_bool_array] = 9e9
        sorted_mzs, b = sampled_mzs.sort(dim=1)
        sorted_mzs[dont_keep_bool_array] = 0
        sorted_intensities = sampled_intensities.gather(1, b)
        sorted_intensities[dont_keep_bool_array] = 0

        return {
            'mz': sorted_mzs[:, :max_seq_length],
            'ab': sorted_intensities[:, :max_seq_length],
        }

    def inptarg(self, batch):
        self.step += 1
        mzab = MzAbInp(batch if self.subsample_rate==0 else self.subsample(batch, self.alpha))
        inp = {
            'x': mzab,
            'charge': batch['charge'],
            'mass': batch['mass'],
            'length': (mzab[...,0]!=0).sum(1),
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
        self.emb = prediction['emb']
        spectrum = prediction['spectrum']
        weights = self.rectify_target_for_looped(spectrum)
        recon_loss = 1 - (self.target*spectrum).sum(1) / self.target.norm(dim=1) / spectrum.norm(dim=1)
        recon_loss *= weights

        mu = prediction['mu']
        std = prediction['std']

        self.kl_loss = -0.5 * torch.sum(1+torch.log(std**2) - mu**2 - std**2, dim=1)
        self.kl_loss = (weights * self.kl_loss).mean()
        
        loss = recon_loss.mean() + (self.kl_weight * self.kl_loss.mean())

        return loss

    def rectify_target_for_looped(self, prediction):
        bs = self.target.shape[0]
        multiple = prediction.shape[0] // self.target.shape[0]
        weight = 1
        if multiple > 1:
            self.target = self.target.repeat(multiple, 1, 1).reshape(-1, self.target.shape[-1])
            #weight = torch.ones(multiple, device=prediction.device, dtype=torch.float32) / (multiple-1)
            #weight[-1] = 1
            #weight = weight[:,None].tile([1, bs]).reshape(-1,)
        return weight

    def log_dict(self):
        rank = True if self.step % 1000 == 0 else False
        dic = compute_embedding_variance_metrics(self.emb, rank=rank)
        return {
            'kl_loss': self.kl_loss.item()
        } | dic

