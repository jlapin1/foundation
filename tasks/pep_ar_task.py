from .base_task import Task
import torch
import torch.nn.functional as F

class PepAR(Task):
    """
    """
    def __init__(self, dictionary, *args, **kwargs):
        super().__init__('both')
        self.SOS = dictionary['<SOS>']
        self.EOS = dictionary['<EOS>']
        self.NT = dictionary['X']
        self.head_kwargs = {}

    def causal_mask(self, x):
        bs, sl = x.shape
        ones = torch.ones(bs, sl, sl, device=x.device)
        mask = 1e7*torch.triu(ones, diagonal=1)
        return mask

    def prepend_start_token(self, x):
        bs, sl = x.shape
        start = torch.tensor(bs*[self.SOS], device=x.device)[:,None]
        return torch.cat([start, x], dim=1)

    def append_null_token(self, x):
        hold = torch.zeros(x.shape[0], 1, dtype=torch.int32, device=x.device)
        end = torch.fill(hold, self.NT)
        out = torch.cat([x, end], axis=1)
        return out

    def replace_with_eos_token(self, x, lengths):
        if len(x.shape) == 1:
            x = x[None]
        bs, sl = x.shape
        batch_inds = torch.arange(bs, device=x.device)
        eos_inds_ = (x==self.NT).int().argmax(dim=1)
        eos_inds = (batch_inds, eos_inds_)
        x[eos_inds] = self.EOS
        return x

    def inptarg(self, batch):
        intseq = batch['intseq']
        bs, sl = intseq.shape
        
        # Must do eos first
        intseq = self.append_null_token(intseq)
        intseq = self.replace_with_eos_token(intseq, batch['peplen']+1)
        intseq = self.prepend_start_token(intseq)
        
        attention_mask = self.causal_mask(intseq[:, :-1])

        inp = {
            'intseq': intseq[:, :-1],
            'mask': attention_mask,
        }

        self.target = intseq[:,1:]
        self.loss_mask = (self.target != self.NT).float()
        
        return inp

    def loss(self, prediction):
        # prediction: (bs, seq_len, num_classes)
        logits = prediction.permute(0,2,1)
        loss = F.cross_entropy(logits.float(), self.target, reduction='none')
        loss *= self.loss_mask
        loss = loss.sum(1) / self.loss_mask.sum(1)

        return loss

    def log_dict(self, *args, **kwargs):
        return {}

    def on_train_step_end(self, **kwargs):
        pass
