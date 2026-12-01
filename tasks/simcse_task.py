from .base_task import Task, MzAbInp
import torch
import torch.nn.functional as F
import math
import numpy as np
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SimCSE(Task):
    def __init__(self, mask_token, temp: float=0.05, mask_rate=0, **kwargs):
        super().__init__('both')
        self.mask_token = mask_token
        self.temp = temp
        self.mask_rate = mask_rate
    
    def inptarg(self, batch):
        # Double batch
        intseq = torch.cat([batch['intseq'], batch['intseq']], dim=0)
        if self.mask_rate > 0:
            rand = torch.rand_like(intseq.float())
            rand[intseq == self.mask_token - 1] = 1.0
            intseq[rand < self.mask_rate] = self.mask_token
        inp = {
            'intseq': intseq,
        }

        return inp

    def loss(self, prediction):
        bs, dim = prediction.shape
        z1, z2 = prediction.split(bs//2, dim=0)
        
        z1 = F.normalize(z1, p=2, dim=-1)
        z2 = F.normalize(z2, p=2, dim=-1)

        # Compute scaled pairwise cosine similarity matrix
        logits_a_to_b =(z1 @ z2.T) / self.temp
        logits_b_to_a = logits_a_to_b.T

        # Ground truth matches lie along diagonal
        targets = torch.arange(bs//2, device=device, dtype=torch.long)

        # Symmetric cross-entropy over both retrieval directions
        loss_a = F.cross_entropy(logits_a_to_b, targets, reduction='none')
        loss_b = F.cross_entropy(logits_b_to_a, targets, reduction='none')
        loss = 0.5 * (loss_a + loss_b)

        return loss

    def on_train_step_end(self, **kwargs):
        pass
