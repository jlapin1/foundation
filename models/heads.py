import numpy as np
import models.model_parts as mp
import torch as th
from torch import nn
from .vae_decoder import AEDecoder, VAEDecoder

class DummyOpt:
    def __init__(self):
        self.param_groups = [0,{'lr':0}]
    def step(self):
        pass
    def to(self, *args, **kwargs):
        pass
    def zero_grad(self):
        pass

class DummyModel:
    def __init__(self, class_token=True):
        self.class_token = class_token
    def to(self, *args, **kwargs):
        pass
    def __call__(self, emb, **kwargs):
        return emb[:, 0] if self.class_token else emb

class SimCSEHead(nn.Module):
    def __init__(self, in_units):
        super(SimCSEHead, self).__init__()
        self.mlp = nn.Linear(in_units, in_units)
    def forward(self, emb):
        return self.mlp(emb)

class ClassifierHead(nn.Module):
    # Outputs a desired number (num_classes) of classes
    # - One number for the ENTIRE SPECTRUM if spectrum_wise=False
    # - One number for EACH PEAK if spectrum_wise=True
    def __init__(self,
                 num_classes,
                 in_units,
                 penult_units,
                 norm_type='layer',
                 prenorm=False,
                 spectrum_wise=False,
                 ):
        super(ClassifierHead, self).__init__()
        self.num_classes = num_classes
        self.penult_units = penult_units
        self.norm_type = norm_type
        self.spectrum_wise = spectrum_wise
        
        norm = mp.get_norm_type(norm_type)

        self.penult = nn.Sequential(
            norm(penult_units) if prenorm else nn.Identity(),
            nn.Linear(in_units, penult_units),
            nn.GELU(),
            nn.Identity() if prenorm else norm(penult_units)
        )
        
        self.final = nn.Linear(penult_units, num_classes)

    def forward(self, emb):
        out = self.penult(emb)
        out = self.final(out)
        if self.spectrum_wise:
            out = out.mean(dim=1)

        return out

class RegressorHead(nn.Module):
    # Outputs a single number for regression
    # - spectrum_wise==False -> per peak
    # - spectrum_wise==True -> per spectrum
    def __init__(self,
                 in_units,
                 penult_units,
                 norm_type='layer',
                 spectrum_wise=True,
                 activation=None,
                 scale=1.0,
                 ):
        super(RegressorHead, self).__init__()
        self.norm_type = norm_type
        norm = mp.get_norm_type(norm_type)
        self.spectrum_wise = spectrum_wise
        self.act = lambda x: (
            x.tanh() if activation == 'tanh' else x
        )
        self.scale = scale

        self.penult = nn.Sequential(
            nn.Linear(in_units, penult_units),
            nn.GELU(),
            norm(penult_units),
        )

        self.final = nn.Linear(penult_units, 1)

    def forward(self, emb):
        out = self.penult(emb)
        out = self.final(out)
        if self.spectrum_wise:
            out = out.mean(dim=1)
        out = self.scale * self.act(out)

        return out.squeeze()

class SequenceHead(nn.Module):
    def __init__(self, 
                 in_units,
                 final_units,
                 in_seq_len,
                 final_seq_len,
                 penult_units=512,
                 drop_rate=0,
                 norm_type='layer'
                 ):
        super(SequenceHead, self).__init__()
        self.final_units = final_units
        self.final_seq_len = final_seq_len
        self.penult_units = penult_units
        self.norm_type = norm_type
        
        norm = mp.get_norm_type(norm_type)

        self.penult = nn.Sequential(
            nn.Linear(in_units, penult_units), 
            nn.GELU(), 
            norm(penult_units),
        )

        self.final_sl = (
            nn.Sequential(
                nn.Linear(in_seq_len, final_seq_len),
                nn.GELU(),
                norm(final_seq_len),
            )
            if final_seq_len is not None else
            None
        )
        self.drop = nn.Identity() if drop_rate==0 else nn.Dropout(drop_rate)
        self.final_ch = ( 
            nn.Linear(penult_units, final_units) 
            if final_units is not None else 
            nn.Identity()
        )
    
    def forward(self, emb):
        out = self.penult(emb)
        if self.final_sl is not None:
            out = self.final_sl(out.permute([0,2,1]))
            out = out.permute([0,2,1])
        out = self.drop(out)
        out = self.final_ch(out)
        
        return out

class SpectrumHead(nn.Module):
    def __init__(self,
                 in_units,
                 bins,
                 penult_units=512,
                 sequence_length=100,
                 out_types=['mz', 'ab'],
                 norm_type='layer',
                 ):
        super(SpectrumHead, self).__init__()
        self.in_units = in_units
        self.bins = bins
        self.out_types = out_types
        self.penult_units = penult_units
        self.norm_type = norm_type
        
        norm = mp.get_norm_type(norm_type)

        self.penult = nn.Sequential(
            nn.Linear(in_units, penult_units),
            nn.GELU(),
            norm(penult_units),
        )
        
        # Do not accomodate rank with mz/ab
        if 'mz' in out_types:
            self.final_mz = nn.Linear(penult_units, bins)
        if 'ab' in out_types:
            self.final_ab = nn.Linear(penult_units, bins)
    
    def forward(self, emb):
        out = self.penult(emb)
            
        if 'mz' in self.out_types:
            mz = self.final_mz(out)
        else:
            mz = None
            
        if 'ab' in self.out_types:
            ab = self.final_ab(out)
        else:
            ab = None

        return {'mz': mz, 'ab': ab}

class PLClassifierHead(nn.Module):
    def __init__(
        self,
        in_units,
        final_units=128,
    ):
        super(PLClassifierHead, self).__init__()
        self.finalq = nn.Linear(in_units, final_units)
        self.finalk = nn.Linear(in_units, final_units)

    def forward(self, emb):
        Q = self.finalq(emb).mean(1) # bs, units
        K = self.finalk(emb).mean(1) # bs, units
        logits = th.einsum('ab,cb->ac', Q, K)
        return logits

class MLMHead(nn.Module):
    # BERT-style token prediction head: per-token features -> vocabulary logits
    def __init__(self, in_units, num_classes, penult_units=512):
        super(MLMHead, self).__init__()
        self.penult = nn.Sequential(
            nn.Linear(in_units, penult_units),
            nn.GELU(),
            nn.LayerNorm(penult_units),
        )
        self.final = nn.Linear(penult_units, num_classes)

    def forward(self, emb):
        return self.final(self.penult(emb)) # bs, seq_len, num_classes

class Pep2SpecHead(nn.Module):
    def __init__(self, in_units, spectrum_size, num_classes, d=32, h=4, penult_units=256):
        super(Pep2SpecHead, self).__init__()
        self.d = d
        self.h = h
        self.spectrum_size = spectrum_size

        self.Wk = nn.Linear(in_units, d*h)
        self.Wv = nn.Linear(in_units, d*h)
        self.start_tensor = nn.Parameter(th.randn(spectrum_size, d, h))
        self.Wo = nn.Linear(d*h, penult_units)
        self.norm = nn.LayerNorm(penult_units)
        self.seq = nn.Sequential(
            nn.Linear(penult_units, penult_units),
            nn.ReLU(),
            nn.Linear(penult_units, num_classes),
            nn.Sigmoid()
        )

    def forward(self, emb):
        bs, sl, units = emb.shape
        K = self.Wk(emb).reshape(bs, sl, self.d, self.h)
        V = self.Wv(emb).reshape(bs, sl, self.d, self.h)
        QK = th.einsum("abc,debc->daec", self.start_tensor, K) # bs, spectrum_size, sl, heads
        attention_map = QK.softmax(dim=2)
        QKV = th.einsum('abcd,aced->abed', attention_map, V) # bs, spectrum_size, self.d, heads
        QKV = QKV.reshape(bs, self.spectrum_size, -1)
        O = self.Wo(QKV) # No skip connection
        O = self.norm(O)
        output = self.seq(O)
        return output

class Header(nn.Module):
    def __init__(self, 
                 head_dic,
                 final_seq_len=None,
                 final_ch=None,
                 lr=1e-7
                 ):
        super(Header, self).__init__()
        self.head_dic = head_dic
        self.name = 'head'

        IU = head_dic['in_units']
        self.heads = {}
        if 'pepseq' in head_dic.keys():
            dic = head_dic['pepseq']
            self.heads['pepseq'] = SequenceHead(**dic, in_units=IU)
        
        if 'nary_ab' in head_dic.keys():
            dic = head_dic['nary_ab']
            self.heads['nary_ab'] = ClassifierHead(**dic, in_units=IU)

        if 'NaryTask' in head_dic.keys():
            dic = head_dic['NaryTask']
            self.heads['NaryTask'] = ClassifierHead(**dic, in_units=IU)

        if 'hidden_ab' in head_dic.keys():
            dic = head_dic['hidden_ab']
            self.heads['hidden_ab'] = SpectrumHead(**dic, in_units=IU)

        if 'hidden_mz' in head_dic.keys():
            dic = head_dic['hidden_mz']
            self.heads['hidden_mz'] = SpectrumHead(**dic, in_units=IU)
        
        if 'hidden_spectrum' in head_dic.keys():
            dic = head_dic['hidden_spectrum']
            self.heads['hidden_spectrum'] = SpectrumHead(**dic, in_units=IU)
        
        if 'hidden_charge' in head_dic.keys():
            dic = head_dic['hidden_charge']
            self.heads['hidden_charge'] = ClassifierHead(**dic, in_units=IU)
        
        if 'hidden_mass' in head_dic.keys():
            dic = head_dic['hidden_mass']
            dic['num_classes'] = 3001
            self.heads['hidden_mass'] = ClassifierHead(**dic, in_units=IU)
        
        if 'mass_competition' in head_dic.keys():
            dic = head_dic['mass_competition']
            self.heads['mass_competition'] = PLClassifierHead(**dic, in_units=IU)

        if 'maldi' in head_dic.keys():
            dic = head_dic['Maldi']
            self.heads['Maldi'] = ClassifierHead(**dic, in_units=IU)
        
        if 'resid_regr' in head_dic.keys():
            dic = head_dic['resid_regr']
            self.heads['resid_regr'] = RegressorHead(**dic, in_units=IU)
        
        if 'AE' in head_dic.keys():
            dic = head_dic['AE']
            self.heads['AE'] = AEDecoder(**dic, in_units=IU)

        if "VAE" in head_dic.keys():
            dic = head_dic['VAE']
            self.heads['VAE'] = VAEDecoder(**dic, in_units=IU)

        if "JEPA" in head_dic.keys():
            from .jepa_modules import JEPAPredictor
            dic = head_dic['JEPA']
            self.heads['JEPA'] = JEPAPredictor(**dic, in_units=IU)

        if "LeJEPA" in head_dic.keys():
            self.heads['LeJEPA'] = DummyModel(class_token=True)
            #from .jepa_modules import LeJEPAProjector
            #dic = head_dic['LeJEPA']
            #self.heads['LeJEPA'] = LeJEPAProjector(**dic, in_units=IU)

        if "Data2Vec" in head_dic.keys():
            from .data2vec_modules import Data2VecPredictor
            dic = head_dic['Data2Vec']
            self.heads['Data2Vec'] = Data2VecPredictor(**dic, in_units=IU)

        if "Contrastive" in head_dic.keys():
            self.heads['Contrastive'] = DummyModel(class_token=True)

        if "SimCSE" in head_dic.keys():
            self.heads['SimCSE'] = SimCSEHead(in_units=IU)

        if "PeptideMLM" in head_dic.keys():
            dic = head_dic['PeptideMLM']
            self.heads['PeptideMLM'] = MLMHead(**dic, in_units=IU)

        if "PepVAE" in head_dic.keys():
            from .pep_vae_decoder import PepVAEDecoder
            dic = head_dic['PepVAE']
            self.heads['PepVAE'] = PepVAEDecoder(**dic, in_units=IU)

        if "PepAR" in head_dic.keys():
            dic = head_dic['PepAR']
            self.heads['PepAR'] = MLMHead(**dic, in_units=IU)

        if "PepMS2" in head_dic.keys():
            dic = head_dic['PepMS2']
            self.heads['PepMS2'] = ClassifierHead(**dic, in_units=IU, spectrum_wise=False)

        if "PepMS2FP" in head_dic.keys():
            dic = head_dic['PepMS2FP']
            self.heads['PepMS2FP'] = Pep2SpecHead(**dic, in_units=IU)

        self.opts = {}
        for key in self.heads.keys():
            try:
                optimizer = th.optim.Adam(self.heads[key].parameters(), lr=lr)
            except:
                optimizer = DummyOpt()
            
            self.opts[key] = optimizer

    def forward(self, emb, outs='all', head_kwargs={}):
        out = {}
        if outs=='all': outs = self.heads.keys()
        
        for head_type in outs:
            out[head_type] = self.heads[head_type](emb=emb, **head_kwargs)
        
        return out


