from .base_task import Task, MzAbInp, peak_sampling
import torch
import torch.nn.functional as F
from models.jepa_modules import LeJEPAProjector
import numpy as np
from copy import deepcopy
from utils import compute_embedding_variance_metrics
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

local_MzAbInp = lambda batch: MzAbInp(batch), None
local_custom_sampler = lambda ab, alpha: torch.where(ab==0, 0, peak_sampling(ab, alpha))

def sigreg_loss(
    z: torch.Tensor,
    num_slices: int = 256,
    knots: int = 17,
    t_max: float = 3.0,
) -> torch.Tensor:
    
    dirs = F.normalize(torch.randn(z.shape[-1], num_slices, device=z.device), dim=0)
    proj = z @ dirs # [B, K]

    t = torch.linspace(0, t_max, knots, device=z.device)
    w = torch.full_like(t, 2 * t_max / (knots - 1))
    w[[0, -1]] /= 2
    phi = torch.exp(-t**2 / 2)
    x = proj.unsqueeze(-1) * t # [B, R, knots]
    err = (x.cos().mean(1) - phi)**2 + x.sin().mean(1)**2
    
    return  ((err * phi) @ w).mean() * z.size(1)

class LeJEPA(Task):
    def __init__(self, encoder, local_views=4, local_ss_rate=0.4, global_views=2, global_ss_rate=0.9, lam=0.05, alpha=0.5):
        super().__init__('both')
        self.local_views = local_views
        self.local_ss_rate = local_ss_rate
        self.global_views = global_views
        self.global_ss_rate = global_ss_rate
        self.lam = lam
        self.alpha = alpha
        
        # Models
        self.encoder = encoder
        self.projector = LeJEPAProjector(encoder.run_units)
        self.projector.train()
        self.projector.to(device)
        self.projector_opt = torch.optim.Adam(self.projector.parameters(), lr=1e-7)
        
        self.step = 0

    def subsample(self, batch, rate, alpha=0.5, renormalize=True):
        device = batch['mz'].device
        
        # How many peaks should we keep
        keep_amount = (batch['length']*rate).round().int()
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
        sampled_mzs = batch['mz'].gather(1, a)                          # Top sampled all to the left
        sampled_intensities = batch['ab'].gather(1, a)                  # Same
        exclude_bool_array = torch.where(array >= keep_amount[:,None])  # False to the left, True to the right
        sampled_mzs[exclude_bool_array] = 9e9                           # Excludes set to 9e9
        sorted_mzs, b = sampled_mzs.sort(dim=1)                         # Includes to the left (sorted by ascending m/z), excludes to the right
        sorted_mzs[exclude_bool_array] = 0                              # Excludes set to 0
        sorted_intensities = sampled_intensities.gather(1, b)           # Includes to the left (sorted by ascending m/z), excludes to the right
        sorted_intensities[exclude_bool_array] = 0                      # Excludes set to 0
        if renormalize:
            sorted_intensities /= sorted_intensities.max(dim=1, keepdims=True)[0]

        return {
            'mz': sorted_mzs[:, :max_seq_length],
            'ab': sorted_intensities[:, :max_seq_length],
            'charge': batch['charge'],
            'mass': batch['mass'],
            'length': batch['length'],
        }, a[:,:max_seq_length]

    def expand_batch(self, batch, n=4, mode=1):
        for key, value in batch.items():
            if mode == 0:
                if type(value) in [torch.Tensor, np.ndarray]:
                    repeat_nums = (n,) + (batch[key].ndim-1) * (1,)
                    batch[key] = value.repeat(repeat_nums)
                elif type(value) == list:
                    batch[key] = n * value
            else:
                reshape = list(value.shape)
                reshape[0] = n * reshape[0]
                tiles = (1, n) + (value.ndim-1) * (1,)
                if type(value) == torch.Tensor:
                    value = value[:,None].tile(tiles).reshape(reshape)
                elif type(value) == np.ndarray:
                    value = np.tile(value[:,None], tiles).reshape(reshape)
                elif type(value) == list:
                    value = list(np.array(value)[:,None].tile(1,n).reshape(-1,))
                batch[key] = value

    def join_views(self, global_views, local_views):
        device = global_views['mz'].device
        bsg, slg = global_views['mz'].shape
        bsl, sll = local_views['mz'].shape
        diff = slg - sll
        append = torch.zeros(bsl, diff, device=device)
        for (gkey, gvalue), (lkey, lvalue) in zip(global_views.items(), local_views.items()):
            if gkey in ['mz', 'ab']:
                lvalue = torch.cat([lvalue, append], dim=1)
            global_views[gkey] = torch.cat([gvalue, lvalue], dim=0)

        return global_views, (bsg, bsl)

    def inptarg(self, batch):
        self.step += 1
        BS, SL = batch['mz'].shape
        
        # local views
        batch_local = deepcopy(batch)
        self.expand_batch(batch_local, n=self.local_views)
        local_views, locasort = self.subsample(batch_local, self.local_ss_rate, self.alpha)
        batch_local['length'] = (local_views['mz']!=0).sum(1)
        
        # global views
        self.expand_batch(batch, n=self.global_views)
        global_views, globasort = self.subsample(batch, self.global_ss_rate, self.alpha)
        batch['length'] = (global_views['mz']!=0).sum(1)
        
        # Full batch
        self.bss = (len(batch['length']), len(batch_local['length']))
        #batch, batch_sizes = self.join_views(global_views, local_views)
        #self.bss = batch_sizes
        local_inp = {
            'x': MzAbInp(local_views),
            'charge': batch_local['charge'],
            'mass': batch_local['mass'],
            'length': batch_local['length'],
        }
        self.local_prediction = self.encoder(**local_inp)['emb'][:,0]
        
        # Only global views go through training function
        inp = {
            'x': MzAbInp(batch),
            'charge': batch['charge'],
            'mass': batch['mass'],
            'length': batch['length']
        }
        
        return inp
    
    def loss(self, prediction, mode=1):
        # Global
        bsg, dg = prediction.shape
        zg = self.projector(prediction).reshape(bsg//self.global_views, self.global_views, dg).permute([1,0,2])
        # Local
        bsl, dl = self.local_prediction.shape
        zl = self.projector(self.local_prediction).reshape(bsl//self.local_views, self.local_views, dl).permute([1,0,2])
        # Concatenated together
        z = torch.cat([zg, zl], dim=0)
        center = z[:self.global_views].mean(0)
        self.inv = (z - center).square().mean()
        self.sr_loss = sigreg_loss(z)
        loss = (1 - self.lam)*self.inv + self.lam*self.sr_loss
        return loss
    
    def on_train_step_end(self, *args, **kwargs):
        self.projector_opt.step()
        self.projector_opt.param_groups[0]['lr'] = kwargs['opt'].param_groups[0]['lr']

    def on_save(self, save_directory, remark):
        torch.save(self.target_encoder.state_dict(), f"{save_directory}/weights/target_encoder_JEPA_{remark}.wts")

    def log_dict(self):
        rank = True if self.step % 100 == 0 else False
        dic = compute_embedding_variance_metrics(self.local_prediction[::self.local_views], rank=rank)
        return {
            "lejepa_sim_loss": self.inv.item(),
            "sigreg_loss": self.sr_loss.item()
        } | dic

