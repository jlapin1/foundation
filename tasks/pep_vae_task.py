from .base_task import Task
import torch
from torch.nn import functional as F

class PepVAE(Task):
    """
    Variational autoencoder on peptide sequences.

    The encoder's class token gives (mu, std); PepVAEDecoder reconstructs the
    peptide non-autoregressively from z. Token layout (set by SimCSEEncoder):
    real residues are 0..mask_token-2 and padding 'X' is mask_token-1, so the
    decoder predicts mask_token classes (residues + 'X').

    Targets are intseq with one extra 'X' column appended, so every peptide
    has a stop token at index `length`. The loss covers the residues plus that
    first 'X'; positions after it are ignored.

    recon_reduction='sum' is the Gaussian-VAE negative log-likelihood (sum
    over positions); 'mean' averages over positions instead, which keeps the
    reconstruction term on a ~[0, ln(V)] scale but makes the effective KL
    weight depend on peptide length.
    """
    def __init__(self, mask_token, kl_weight=1.0, recon_reduction='sum', **kwargs):
        super().__init__('both')
        assert recon_reduction in ['sum', 'mean']
        self.pad_token = mask_token - 1
        self.num_classes = mask_token
        self.kl_weight = kl_weight
        self.recon_reduction = recon_reduction
        self.head_kwargs = {}

        self.target = None
        self.loss_mask = None
        self.logs = {}

    def inptarg(self, batch):
        intseq = batch['intseq'].long()
        bs, sl = intseq.shape
        length = (intseq != self.pad_token).sum(1)

        # Append a stop 'X' so even max-length peptides have one
        stop = torch.full((bs, 1), self.pad_token, dtype=intseq.dtype, device=intseq.device)
        self.target = torch.cat([intseq, stop], dim=1) # bs, sl+1
        positions = torch.arange(sl+1, device=intseq.device)[None]
        self.loss_mask = positions <= length[:,None] # residues + first 'X'

        self.head_kwargs = {'seq_len': sl+1}

        inp = {
            'intseq': intseq,
            'pool': 'class', # class-token vector for the bottleneck
        }

        return inp

    def loss(self, prediction):
        logits = prediction['logits'].float() # bs, sl+1, num_classes
        mask = self.loss_mask.float()

        ce = F.cross_entropy(logits.transpose(1, 2), self.target, reduction='none') # bs, sl+1
        recon_loss = (ce * mask).sum(1)
        if self.recon_reduction == 'mean':
            recon_loss = recon_loss / mask.sum(1)

        mu = prediction['mu'].float()
        std = prediction['std'].float()
        kl_loss = -0.5 * torch.sum(1 + torch.log(std**2) - mu**2 - std**2, dim=1)

        loss = recon_loss + self.kl_weight * kl_loss # per peptide

        with torch.no_grad():
            correct = (logits.argmax(-1) == self.target) | ~self.loss_mask
            token_correct = (correct & self.loss_mask).sum() / self.loss_mask.sum()
            self.logs = {
                'PepVAE_recon_loss': recon_loss.mean().item(),
                'PepVAE_kl_loss': kl_loss.mean().item(),
                'PepVAE_accuracy': token_correct.item(),
                'PepVAE_peptide_accuracy': correct.all(1).float().mean().item(),
            }

        return loss

    def log_dict(self, *args, **kwargs):
        return self.logs

    def on_train_step_end(self, **kwargs):
        self.target = None
        self.loss_mask = None
