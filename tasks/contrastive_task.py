from .base_task import Task, MzAbInp
import torch
import torch.nn.functional as F
import math
import numpy as np
from models.peptide_encoder import PeptideEncoder
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Contrastive(Task):
    def __init__(self, peptide_encoder_dic, **kwargs):
        super().__init__('both')
        self.max_log_scale = math.log(100.0)
        init_temperature = 0.07
        init_log_scale = math.log(1.0 / init_temperature)
        self.log_scale = init_log_scale
        
        self.peptide_encoder = PeptideEncoder(**peptide_encoder_dic)
        self.peptide_encoder.to(device)
        self.opt = torch.optim.Adam(self.peptide_encoder.parameters(), lr=1e-7)
    
    def inptarg(self, batch):
        mzab = MzAbInp(batch)
        inp = {
            'x': mzab,
            'charge': batch['charge'],
            'mass': batch['mass'],
            'length': (mzab[...,0]!=0).sum(1),
        }

        out = self.peptide_encoder(batch['intseq'])
        _, pe_embedding = self.peptide_encoder.remove_pretoken(out)

        self.pe_embedding = pe_embedding

        return inp

    def loss(self, prediction):
        # L2 Normalize embeddings onto the unit hypersphere
        se = F.normalize(prediction, p=2, dim=-1)
        pe = F.normalize(self.pe_embedding, p=2, dim=-1)
        
        # Clamp log_scale to prevent training instability
        log_scale = min(self.max_log_scale, math.exp(self.log_scale))
        logit_scale = log_scale

        # Compute scaled pairwise cosine similarity matrix
        logits_a_to_b = logit_scale * (se @ pe.T)
        logits_b_to_a = logits_a_to_b.T

        # Ground truth matches lie along diagonal
        batch_size = se.size(0)
        targets = torch.arange(batch_size, device=device, dtype=torch.long)

        # Symmetric cross-entropy over both retrieval directions
        loss_a = F.cross_entropy(logits_a_to_b, targets, reduction='none')
        loss_b = F.cross_entropy(logits_b_to_a, targets, reduction='none')
        loss = 0.5 * (loss_a + loss_b)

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
    
    def on_train_step_end(self, **kwargs):
        self.opt.step()
        self.opt.param_groups[-1]['lr'] = kwargs['opt'].param_groups[-1]['lr']
        self.opt.zero_grad()

