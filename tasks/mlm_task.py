from .base_task import Task
import torch
import torch.nn.functional as F

class PeptideMLM(Task):
    """
    BERT-style masked language modeling on peptide sequences.

    Token layout (set by SimCSEEncoder): real residues are 0..mask_token-2,
    padding 'X' is mask_token-1, '<MASK>' is mask_token. Only real residues
    are ever selected, so the head predicts mask_token-1 classes.

    Of the selected positions, (1 - random_rate - keep_rate) are replaced by
    <MASK>, random_rate by a random residue, and keep_rate are left unchanged.
    Every peptide gets at least one selected position so the loss is never
    empty.
    """
    def __init__(self, mask_token, mask_rate=0.15, random_rate=0.1, keep_rate=0.1, **kwargs):
        super().__init__('both')
        assert 0 < mask_rate <= 1
        assert random_rate + keep_rate <= 1
        self.mask_token = mask_token
        self.pad_token = mask_token - 1
        self.num_classes = mask_token - 1
        self.mask_rate = mask_rate
        self.random_rate = random_rate
        self.keep_rate = keep_rate
        self.head_kwargs = {}

        self.targets = None
        self.selected = None
        self.last_accuracy = None

    def inptarg(self, batch):
        intseq = batch['intseq'].long()
        is_residue = intseq != self.pad_token

        # Select positions to predict (residues only)
        rand = torch.rand(intseq.shape, device=intseq.device)
        rand[~is_residue] = 2.0
        selected = rand < self.mask_rate
        # Guarantee >=1 selected residue per peptide (the lowest draw)
        force = torch.zeros_like(selected)
        force.scatter_(1, rand.argmin(dim=1, keepdim=True), True)
        selected = (selected | force) & is_residue

        # 80/10/10 corruption of the selected positions
        corrupt = intseq.clone()
        action = torch.rand(intseq.shape, device=intseq.device)
        to_mask = selected & (action < 1 - self.random_rate - self.keep_rate)
        to_random = selected & (action >= 1 - self.random_rate - self.keep_rate) & (action < 1 - self.keep_rate)
        corrupt[to_mask] = self.mask_token
        random_tokens = torch.randint_like(intseq, 0, self.num_classes)
        corrupt[to_random] = random_tokens[to_random]

        self.targets = intseq[selected]
        self.selected = selected

        # Attention is unmasked in PeptideEncoder, so padding positions are
        # left as 'X' exactly as in SimCSE.
        inp = {
            'intseq': corrupt,
            'pool': False, # per-token features for the MLM head
        }

        return inp

    def loss(self, prediction):
        # prediction: (bs, seq_len, num_classes)
        #prediction = prediction[:,1:]
        logits = prediction[self.selected]
        loss = F.cross_entropy(logits.float(), self.targets, reduction='none')
        with torch.no_grad():
            self.last_accuracy = (logits.argmax(-1) == self.targets).float().mean().item()

        return loss

    def log_dict(self, *args, **kwargs):
        if self.last_accuracy is None:
            return {}
        return {'PeptideMLM_accuracy': self.last_accuracy}

    def on_train_step_end(self, **kwargs):
        self.targets = None
        self.selected = None
