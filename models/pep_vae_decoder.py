import torch as th
from torch import nn
from torch.nn import functional as F
import models.model_parts as mp

def pep_vae_init(module):
    # Same initialization as PeptideEncoder's model_init
    if isinstance(module, mp.SelfAttention):
        module.qkv.weight = nn.init.normal_(module.qkv.weight, 0, 0.03)
        module.qkv.bias = nn.init.zeros_(module.qkv.bias)
        module.Wo.weight = nn.init.normal_(module.Wo.weight, 0, 0.01)
        module.Wo.bias = nn.init.zeros_(module.Wo.bias)
    if isinstance(module, mp.FFN):
        module.W1.weight = nn.init.normal_(module.W1.weight, 0, 0.03)
        module.W1.bias = nn.init.zeros_(module.W1.bias)
    if isinstance(module, PepVAEDecoder):
        if module.learned_start:
            module.start_tensor = nn.init.normal_(module.start_tensor)

class PepVAEDecoder(nn.Module):
    """
    Non-autoregressive peptide decoder for the PepVAE task.

    The class-token embedding is mapped to (mu, std), z is sampled, and
    proj(z) is
      - prepended as a latent token, and
      - replicated across seq_len positions with a positional encoding added.
    Self-attention blocks (no causal mask) then mix the positions, and every
    position predicts a token over residues + 'X' (stop/padding). The
    prepended latent token is dropped from the output.
    """
    def __init__(
        self,
        in_units,
        num_classes,
        latent_dim=128,
        running_units=256,
        depth=3,
        d=64,
        h=8,
        ffn_multiplier=2,
        dropout=0,
        prenorm=True,
        norm_type='layer',
        max_len=100,
        use_softplus_std=False,
        learned_start=False,
    ):
        super(PepVAEDecoder, self).__init__()
        self.latent_dim = latent_dim
        self.max_len = max_len
        self.use_softplus_std = use_softplus_std
        self.learned_start = learned_start

        # Bottleneck
        self.fc = nn.Linear(in_units, 2*latent_dim)

        # Latent -> decoder tokens
        self.latent_proj = nn.Linear(latent_dim, running_units)
        arng = th.arange(0, max_len, 1, dtype=th.float32)
        self.pos = nn.Parameter(
            mp.FourierFeatures(arng, 1, 500, running_units),
            requires_grad=False
        )
        self.alpha_pos = nn.Parameter(th.tensor(1.0), requires_grad=True)

        # Middle
        attention_dict = {
            'indim': running_units,
            'd': d,
            'h': h,
            'dropout': dropout,
            'alphabet': False,
        }
        ffn_dict = {
            'indim': running_units,
            'unit_multiplier': ffn_multiplier,
            'dropout': dropout,
            'alphabet': False,
        }
        self.main = nn.ModuleList([
            mp.TransBlock(
                attention_dict,
                ffn_dict,
                prenorm=prenorm,
                norm_type=norm_type,
                embed_type=None,
                is_cross=False,
            )
            for _ in range(depth)
        ])
        if self.learned_start:
            self.start_tensor = nn.Parameter(th.randn(max_len, running_units), requires_grad=True)

        # Last
        self.final = nn.Sequential(
            nn.LayerNorm(running_units),
            nn.Linear(running_units, num_classes),
        )

        self.apply(pep_vae_init)

    def _sigma_to_std(self, sigma: th.Tensor, eps: float=1e-8) -> th.Tensor:
        if self.use_softplus_std:
            return F.softplus(sigma) + eps
        else:
            return th.exp(0.5 * sigma)

    def reparameterize(self, mu: th.Tensor, std: th.Tensor) -> th.Tensor:
        eps = th.randn_like(std)
        return mu + eps * std

    def decode(self, z: th.Tensor, seq_len: int) -> th.Tensor:
        bs, _ = z.shape
        assert seq_len <= self.max_len, f"seq_len {seq_len} > max_len {self.max_len}"
        latent = self.latent_proj(z) # bs, units
        if self.learned_start:
            tensor_to_cat = self.start_tensor[None, :seq_len].tile([bs, 1, 1])
        else:
            tensor_to_cat = latent[:,None] + self.alpha_pos*self.pos[:seq_len][None] # bs, sl, units
        out = th.cat([latent[:,None], tensor_to_cat], dim=1) # bs, 1+sl, units

        for layer in self.main:
            out = layer(out)['out']

        return self.final(out[:,1:]) # bs, sl, num_classes

    def forward(self, emb, seq_len):
        # emb: (bs, in_units) class-token embedding
        mu, sigma = self.fc(emb).chunk(2, dim=-1)
        std = self._sigma_to_std(sigma)
        z = self.reparameterize(mu, std)

        logits = self.decode(z, seq_len)

        return {'logits': logits, 'mu': mu, 'std': std}

    def sample(self, batch_size: int, seq_len: int) -> th.Tensor:
        z = th.randn(batch_size, self.latent_dim, device=self.pos.device)

        return self.decode(z, seq_len).argmax(-1)
