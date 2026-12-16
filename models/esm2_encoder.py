"""Pretrained ESM-2 protein language model as a peptide encoder.

Drop-in alternative to SimCSEEncoder / PepAREncoder: it takes the project's
integer-encoded peptides (`intseq`, built from the MassiveKB dictionary and
padded with 'X') and returns {'emb': ...}, so it plugs into pep_eval and any
other code that calls `encoder(intseq=...)['emb']`.

ESM-2 only knows the 20 canonical amino acids, so project tokens are mapped
to ESM tokens as follows:
    'A', 'C+57.021', 'M+15.995', ...  -> base residue ('A', 'C', 'M', ...)
    '+42.011', '-17.027', ... (N-term mods without a residue) -> dropped
    'X' (padding)                                              -> dropped
Raw strings can also be passed with `sequences=[...]` (plain amino acids).
"""
import torch as th
from torch import nn
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL = "facebook/esm2_t6_8M_UR50D"


class ESM2Encoder(nn.Module):
    def __init__(
        self,
        dictionary=None,
        model_name=DEFAULT_MODEL,
        freeze=True,
        normalize=False,
        max_length=1024,
    ):
        """
        dictionary: residue -> int map used to build `intseq` (e.g.
            LoaderHF.amod_dic or loaders.load_model.load_dictionary). Needed
            only for the `intseq` input; not modified.
        model_name: any HuggingFace ESM-2 checkpoint, e.g.
            facebook/esm2_t6_8M_UR50D, esm2_t12_35M, esm2_t30_150M,
            esm2_t33_650M_UR50D.
        freeze: turn off gradients for the ESM weights.
        normalize: L2-normalize the pooled embedding.
        max_length: ESM token budget per sequence, including <cls> and <eos>.
        """
        super().__init__()
        self.model_name = model_name
        self.normalize = normalize
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.esm = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        self.running_units = self.esm.config.hidden_size
        self.freeze = freeze
        if freeze:
            self.esm.requires_grad_(False)

        self.dictionary = dictionary
        if dictionary is not None:
            # Lookup table: project token id -> ESM token id (-1 = drop)
            table = th.full((max(dictionary.values()) + 1,), -1, dtype=th.long)
            for token, index in dictionary.items():
                residue = token[0]
                if token != 'X' and residue.isalpha() and residue.isupper():
                    table[index] = self.tokenizer.convert_tokens_to_ids(residue)
                else:
                    table[index] = self.tokenizer.pad_token_id
            self.register_buffer('token_map', table, persistent=False)

    def total_params(self):
        return sum(p.numel() for p in self.parameters())

    def train(self, mode=True):
        # A frozen backbone stays in eval mode (no dropout), as in hold.py.
        super().train(mode)
        if self.freeze:
            self.esm.eval()
        return self

    def intseq_to_esm(self, intseq):
        """Project integer sequences (bs, sl) -> ESM input_ids/attention_mask,
        vectorized: keep mapped residues, left-pack them after <cls>, add <eos>."""
        assert self.dictionary is not None, "ESM2Encoder needs `dictionary` to read intseq"
        tok = self.tokenizer
        esm_ids = self.token_map[intseq]                       # (bs, sl)
        keep = (esm_ids >= 0) & (esm_ids != tok.pad_token_id)
        lengths = keep.sum(1).clamp(max=self.max_length - 0)#2)
        bs = intseq.shape[0]
        width = int(lengths.max()) + 2 if bs else 2 # + cls and eos

        input_ids = th.full((bs, width), tok.pad_token_id, dtype=th.long, device=intseq.device)
        input_ids[:, 0] = tok.cls_token_id
        position = keep.long().cumsum(1)                       # 1-based slot after <cls>
        keep = keep & (position <= lengths[:, None])
        rows = th.arange(bs, device=intseq.device)[:, None].expand_as(keep)
        input_ids[rows[keep], position[keep]] = esm_ids[keep]
        input_ids[th.arange(bs, device=intseq.device), lengths + 1] = tok.eos_token_id
        attention_mask = (input_ids != tok.pad_token_id).long()
        return input_ids, attention_mask

    def sequences_to_esm(self, sequences, device):
        inputs = self.tokenizer(
            list(sequences),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        ).to(device)
        return inputs['input_ids'], inputs['attention_mask']

    def residue_mask(self, input_ids):
        """1 for amino-acid tokens, 0 for <cls>, <eos>, <pad>."""
        tok = self.tokenizer
        return (
            (input_ids != tok.cls_token_id)
            & (input_ids != tok.eos_token_id)
            & (input_ids != tok.pad_token_id)
        )

    def forward(self, intseq=None, sequences=None, pool=True, **kwargs):
        """Give either `intseq` (bs, sl) project tokens or `sequences` (list of
        amino-acid strings). Extra kwargs (charge, energy, ...) are ignored.

        pool=True: {'emb': (bs, hidden)} mean over residue tokens only.
        pool=False: {'emb': (bs, L, hidden), 'mask': (bs, L)} per-residue
            features with <cls> removed. Positions follow the ESM sequence,
            i.e. dropped N-term mod tokens are not represented."""
        device = self.token_map.device if self.dictionary is not None else next(self.parameters()).device
        if sequences is not None:
            input_ids, attention_mask = self.sequences_to_esm(sequences, device)
        else:
            input_ids, attention_mask = self.intseq_to_esm(intseq.to(device))

        with th.set_grad_enabled(th.is_grad_enabled() and not self.freeze):
            hidden = self.esm(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

        mask = self.residue_mask(input_ids)
        if not pool:
            return {'emb': hidden[:, 1:], 'mask': mask[:, 1:]}

        class_token = hidden[:,0]
        mask_f = mask.unsqueeze(-1).to(hidden.dtype)
        emb = (hidden * mask_f).sum(1) / mask_f.sum(1).clamp(min=1e-9)
        if self.normalize:
            emb = nn.functional.normalize(emb, p=2, dim=1)
        return {'emb': emb, 'class_token': class_token}


if __name__ == '__main__':
    dic = {t: i for i, t in enumerate(
        "+42.011 +43.006 +43.006-17.027 -17.027 A C+57.021 D E F G H I K L M "
        "M+15.995 N N+0.984 P Q Q+0.984 R S T V W Y".split())}
    dic['X'] = len(dic)
    model = ESM2Encoder(dic)
    model.eval()
    print(f"{model.model_name}: {model.total_params():,} params, {model.running_units} units")

    peptides = ["GLFDIVKKVVGALGSL", "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK", "RGD"]
    # Same peptides through the project tokenization (with mods + 'X' padding)
    tokens = [
        ['+42.011'] + list("GLFDIVKKVVGALGSL"),
        list("KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK"),
        ['R', 'G', 'D'],
    ]
    intseq = th.tensor([[dic[t] for t in s] + [dic['X']] * (40 - len(s)) for s in tokens])

    with th.no_grad():
        a = model(sequences=peptides)['emb']
        b = model(intseq=intseq)['emb']
    print("Embedding shape:", tuple(b.shape))
    print("intseq vs. strings max abs diff:", (a - b).abs().max().item())
