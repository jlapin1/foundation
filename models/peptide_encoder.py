import sys
from pathlib import Path

# Adds the project root directory (one level up) to Python's path
project_root = Path(__file__).resolve().parent
sys.path.append(str(project_root))

import torch as th
from torch import nn
import model_parts as mp

def model_init(module):
    if isinstance(module, mp.SelfAttention):
        module.qkv.weight = nn.init.normal_(module.qkv.weight, 0, 0.03)
        module.qkv.bias = nn.init.zeros_(module.qkv.bias)
        module.Wo.weight = nn.init.normal_(module.Wo.weight, 0, 0.01)
        module.Wo.bias = nn.init.zeros_(module.Wo.bias)
    if isinstance(module, mp.FFN):
        module.W1.weight = nn.init.normal_(module.W1.weight, 0, 0.03)
        module.W1.bias = nn.init.zeros_(module.W1.bias)
    if isinstance(module, PeptideEncoder):
        if module.use_class_token:
            module.class_token = nn.init.normal_(module.class_token, 0.0, 1.0)

def add_mask(dictionary):
    dictionary['<MASK>'] = len(dictionary)
    return dictionary

class PeptideEncoder(nn.Module):
    def __init__(
        self,
        running_units=256,
        tokens=30,
        max_charge=8,
        num_methods=None,
        d=64,
        h=8,
        ffn_multiplier=2,
        dropout=0,
        alphabet=False,
        rotation_matrix=False,
        prenorm=False,
        norm_type='layer',
        depth=6,
        prec_type='pretoken_separate',
        prec_units=256,
        use_charge=False,
        use_energy=False,
        use_method=False,
        use_instrument=False,
        class_token=True,
        mask_null=False,
        **kwargs
    ):
        super(PeptideEncoder, self).__init__()
        self.use_charge = use_charge
        self.use_energy = use_energy
        self.use_method = use_method
        self.at_least_1 = self.use_charge or self.use_energy or self.use_method
        self.depth = depth
        self.h = h
        self.use_class_token = class_token
        self.mask_null = mask_null

        # Positional information
        arng = th.arange(0, 100, 1, dtype=th.float32)
        self.pos = nn.Parameter(
            mp.FourierFeatures(arng, 1, 500, running_units), 
            requires_grad=False
        )
        #self.pos_seq = nn.Sequential(
        #    nn.Linear(running_units, running_units),
        #    nn.SiLU(),
        #)
        self.alpha_pos = nn.Parameter(th.tensor(0.1), requires_grad=True)

        # Modified sequence embedding
        self.sequence_embedding = nn.Embedding(tokens, running_units)
        
        # Precursor information
        self.prec_type = prec_type
        self.prec_units = running_units if prec_type == 'pretoken' else prec_units
        if prec_type in ['pretoken_fuse', 'pretoken_separate', 'preembed', 'preembed_wb']:
            prec_units = running_units if 'pretoken' in prec_type else prec_units
            if use_charge:
                self.charge_embedder = nn.Embedding(max_charge, prec_units)
            if use_energy:
                self.ce_embedder = nn.Linear(prec_units, prec_units)
            if use_method:
                self.method_embedder = nn.Embedding(num_methods, prec_units)
        self.num = sum([use_charge, use_energy, use_method])
        if self.num > 0:
            self.unite_precursors = nn.Linear(self.num*prec_units, prec_units)
        
        if self.use_class_token:
            self.class_token = nn.Parameter(th.zeros(running_units), requires_grad=True)

        # Middle
        attention_dict = {
            'indim': running_units,
            'd': d,
            'h': h,
            'dropout': dropout,
            'alphabet': alphabet,
            #'rotation_matrix': rotation_matrix,
            #'rotation_values': 100,
        }
        ffn_dict = {
            'indim': running_units,
            'unit_multiplier': ffn_multiplier,
            'dropout': dropout,
            'alphabet': alphabet,
        }
        self.main = nn.ModuleList([
            mp.TransBlock(
                attention_dict, 
                ffn_dict, 
                prenorm=prenorm, 
                norm_type=norm_type, 
                embed_type=(
                    prec_type if 
                    (self.at_least_1 and prec_type in ['preembed', 'preembed_wb']) 
                    else None
                ),
                embed_indim=prec_units,
                is_cross=False,
            )
            for i in range(depth)
        ])

        # Last
        norm = nn.LayerNorm if norm_type == 'layer' else nn.BatchNorm1d
        self.final = nn.Linear(running_units, running_units)
        
        self.global_step = nn.Parameter(th.tensor(0), requires_grad=False)

        self.apply(model_init)

    def total_params(self):
        return sum([m.numel() for m in self.parameters() if m.requires_grad])

    def Precursors(self, charge, ce, method):
        lst = []
        if self.use_charge and charge is not None:
            lst.append(self.charge_embedder(charge-1))
        if self.use_energy:
            lst.append(
                self.ce_embedder(
                    mp.FourierFeatures(ce, 1, 150, self.prec_units)
                )
            )
        if self.use_method:
            lst.append(self.method_embedder(method))
        if lst==[]:
            return None
        joined = nn.functional.silu(th.cat(lst, dim=-1))
        precursor_embedding = self.unite_precursors(joined)

        return precursor_embedding

    def prepend_token(self, token, tensor):
        if token.ndim == 1:
            prepend = token[None, None].tile([tensor.shape[0], 1, 1])
        elif token.ndim == 2:
            prepend = token[:,None]
        elif token.ndim == 3:
            prepend = token
        out = th.cat([prepend, tensor], dim=1)
        return out

    def remove_pretoken(self, tensor):
        prepend = tensor[:,0]
        return tensor[:,1:], prepend

    def add_pretokens(self, tensor, ce_emb, mask=None):
        if self.prec_type is not None and self.num>0 and ce_emb is not None:
            tensor = self.prepend_token(ce_emb, tensor)
        if self.use_class_token:
            if self.prec_type == 'pretoken_fuse':
                tensor[:,0] += self.class_token[None]
                ce_emb = None
            elif self.prec_type == 'pretoken_separate':
                tensor = self.prepend_token(self.class_token, tensor)
                ce_emb = None
            else:
                tensor = self.prepend_token(self.class_token, tensor)
        if mask is not None:
            difference = tensor.shape[1] - mask.shape[1]
            prepend = th.zeros(mask.shape[0], difference, device=mask.device)
            mask = th.cat([prepend, mask], dim=1)

        return tensor, ce_emb, mask

    def create_mask(self, intseq):
        bs, sl = intseq.shape
        if hasattr(self, 'NT') and self.mask_null:
            mask = 9e9 * (intseq == self.NT)
            if self.use_class_token:
                prepend = th.zeros(bs, 1, device=intseq.device)
                mask = th.cat([prepend, mask], dim=1)
                return mask
        else:
            return None

    def pool(self, features, *args, **kwargs):
        if True:
            return features.mean(1)
        if self.use_class_token:
            out = features[:,0]
        else:
            intseq = kwargs['intseq']
            bs, sl = intseq.shape
            peptide_length = (intseq != self.NT).sum(1)
            sequence_mask = th.arange(sl, device=intseq.device)[None].tile([bs, 1]) < peptide_length[:,None]
            # add_pretokens prepends precursor/class pretokens (use_charge, etc.),
            # so features can be wider than intseq. They are real positions, not
            # padding, so they are pooled over too.
            n_pre = features.shape[1] - sl
            if n_pre > 0:
                prepend = th.ones(bs, n_pre, dtype=th.bool, device=intseq.device)
                sequence_mask = th.cat([prepend, sequence_mask], dim=1)
                peptide_length = peptide_length + n_pre
            masked_features = features * sequence_mask[...,None]
            out = masked_features.sum(1) / (peptide_length[:,None] + 1e-9)
        return out

    def forward(
        self,
        intseq, 
        charge=None, 
        energy=None, 
        method=None, 
        instrument=None, 
        return_softmax=False,
        mask=None,
    ):
        mask = self.create_mask(intseq) if mask==None else mask
        sequence = self.sequence_embedding(intseq)
        out = sequence + self.alpha_pos*self.pos[:intseq.shape[1]][None]

        PreEmb = self.Precursors(charge, energy, method) if self.at_least_1 else None
        out, PreEmb, mask = self.add_pretokens(out, PreEmb, mask)
        
        attention_weights = []
        for layer in self.main:
            out_ = layer(out, seq_mask=mask, embed_feats=PreEmb)
            out = out_['out']
            if return_softmax:
                attention_weights.append(out_['other'])
        out = self.final(out)

        return out

class MS2Encoder(PeptideEncoder):
    def __init__(self, dictionary, add_mask_token=False, *args, **kwargs):
        if add_mask_token: dictionary = add_mask(dictionary)
        self.dictionary = dictionary
        self.NT = dictionary['X']
        kwargs['tokens'] = len(dictionary)
        super().__init__(*args, **kwargs)

    def forward(self, *args, pool=False, **kwargs):
        """pool=False (default): per-residue features (bs, seq_len, units), what
        the PepMS2 head consumes. pool=True: one mean-pooled vector per peptide,
        the same pool SimCSEEncoder uses, for pep_eval and other embedding
        comparisons."""
        out = super().forward(*args, **kwargs)
        return {'emb': self.pool(out, *args, **kwargs) if pool else out}

class SimCSEEncoder(PeptideEncoder):
    def __init__(self, dictionary, *args, **kwargs):
        dictionary['<MASK>'] = len(dictionary)
        self.dictionary = dictionary
        self.NT = dictionary['X']
        kwargs['tokens'] = len(dictionary)
        super().__init__(*args, **kwargs)

    def forward(self, *args, pool=True, **kwargs):
        """pool=True: one mean-pooled vector per peptide (SimCSE, pep_eval).
        pool=False: per-residue features (bs, seq_len, units), class token
        stripped, for token-level objectives such as PeptideMLM.
        pool='class': the class-token vector (bs, units), e.g. for PepVAE."""
        out = super().forward(*args, **kwargs)
        out = {'emb': self.pool(out, *args, **kwargs) if pool else out}
        return out

class PepAREncoder(PeptideEncoder):
    def __init__(self, dictionary, *args, **kwargs):
        dictionary['<SOS>'] = len(dictionary)
        dictionary['<EOS>'] = len(dictionary)
        self.EOS = dictionary['<EOS>']
        self.dictionary = dictionary
        kwargs['tokens'] = len(dictionary)
        super().__init__(*args, **kwargs)
    
    def eos_embeddings(self, full, intseq):
        bs, sl, units = full.shape
        batch_ind = th.arange(bs)
        eos_ind = (intseq==self.EOS).int().argmax(dim=1)
        return full[batch_ind, eos_ind]

    def forward(self, *args, **kwargs):
        out = super().forward(*args, **kwargs)
        embedding = out if self.training else self.eos_embeddings(out, kwargs['intseq'])
        return {'emb': embedding}

class VAEMu(nn.Module):
    def __init__(self, encoder, fc):
        super(VAEMu, self).__init__()
        self.encoder = encoder
        self.fc = fc
        self.split_op = lambda x: x.split(fc.out_features//2, dim=1)
    
    def total_params(self):
        return sum([m.numel() for m in self.parameters() if m.requires_grad])

    def forward(self, *args, **kwargs):
        encoder_out = self.encoder(*args, **kwargs)
        mu, var = self.split_op(self.fc(encoder_out['emb']))
        return {'emb': mu, 'var': var}


if __name__ == '__main__':
    model = PeptideEncoder(running_units=512, tokens=28, max_charge=8)
    sequence = th.randint(0, 28, (10, 30))
    charge = th.randint(1, 8, (10,))
    out = model(sequence)
    print(out.shape)
