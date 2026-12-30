from collections import deque
import numpy as np
import torch as th

PEPTIDE_TASKS = ['SimCSE', 'PeptideMLM', 'PepVAE', 'PepAR', 'PepMS2', 'PepMS2FP']

MzAbInp = lambda batch: th.cat(
    [batch['mz'][...,None], batch['ab'][...,None]],
    axis=-1
)

beta_ab_sampler = lambda ab, c0=1.0: th.distributions.Beta(concentration1=ab.clamp(1e-5, 1), concentration0=c0).sample()

custom_sampler = lambda ab, num=1.0: th.rand_like(ab)**(num / ab - 0.9*num) if num>=0 else th.rand_like(ab) # num: higher means more in favor of high intensities

# alpha=0.1 --> no correlation
# alpha=0.5 --> 0.5 correlation
# alpha=1.0 --> 0.9 correlation
def peak_sampling(
    intensities: th.Tensor,
    alpha: float = 0.5,
    gamma: float = 1.0,
    temperature: float = 1.0,
    eps: float = 1e-6,
    return_type: str = "score",
    generator: th.Generator | None = None,
) -> th.Tensor:
    """
    Compute per-peak sampling numbers in [0, 1] whose ranking blends
    uniform random noise and peak intensity.

    intensities: (B, M) in [0, 1]
    alpha: 0.0 -> pure random ranking, 1.0 -> strictly intensity-ordered ranking
    temperature: scales the Gumbel noise (higher = more swaps / noisier)
    return_type:
      - 'rank': normalized rank in [0, 1] (1.0 = highest ranked peak in row)
      - 'score': min-max normalized perturbed scores in [0, 1]
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")

    x = intensities.clamp(0.0, 1.0).to(th.float32)
    shaped = x.pow(gamma) if gamma != 1.0 else x

    # Gumbel(0, 1) noise: -log(-log(u))
    u = th.rand(x.shape, device=x.device, dtype=x.dtype, generator=generator).clamp(1e-6, 1.0 - 1e-6)
    gumbel = -th.log(-th.log(u))

    # Log-intensity term + Gumbel noise, blended by alpha
    log_intensity = th.log(shaped.clamp_min(eps))
    noise_scale = (1.0 - alpha) * temperature
    # Keep a small floor of noise even at alpha=1 only if you want ties broken randomly;
    # here alpha=1.0 has zero noise and alpha=0.0 ignores intensity.
    scores = alpha * log_intensity + noise_scale * gumbel

    if return_type == "score":
        mins = scores.amin(dim=1, keepdim=True)
        maxs = scores.amax(dim=1, keepdim=True)
        return (scores - mins) / (maxs - mins).clamp_min(1e-8)

    if return_type == "rank":
        # argsort twice gives 0-based rank per row (M-1 is highest)
        order = th.argsort(scores, dim=1, descending=False)
        ranks = th.argsort(order, dim=1, descending=False).to(x.dtype)
        denom = max(x.shape[1] - 1, 1)
        return ranks / denom

    raise ValueError(f"Unknown return_type: {return_type}")

class Task:
    def __init__(self, typ, maxlen=50):
        assert typ.lower() in ['mz', 'ab', 'both', 'charge', 'mass']
        self.typ = typ.lower()
        self.maxlen = maxlen
        self.running_loss = {'main': deque(maxlen=maxlen)}
        self.total_loss = {'main': 0}
        self.total_counter = 0
        self.head_kwargs = {}
    
    def add_loss_key(self, key):
        self.running_loss[key] = deque(maxlen=self.maxlen)
        self.total_loss[key] = 0

    def log_loss(self, nploss):
        for key in self.running_loss.keys():
            self.running_loss[key].append(nploss)
            self.total_loss[key] += nploss
        self.total_counter += 1

    def calc_avg_total_loss(self):
        outputs = {}
        for key in self.total_loss.keys():
            outputs[key] = self.total_loss[key] / (self.total_counter+1e-10)
        
        return outputs

    def calc_avg_running_loss(self):
        outputs = {}
        for key in self.running_loss.keys():
            outputs[key] = (
                np.mean(self.running_loss[key]) 
                if len(self.running_loss[key])>0 else 
                0
            )

        return outputs

    def reset_total_loss(self):
        for key in self.total_loss.keys():
            self.total_loss[key] = 0
        self.total_counter = 0

    def inptarg(self, *args, **kwargs):
        pass

    def on_train_step_end(self, *args, **kwargs):
        pass

    def on_save(self, save_directory, *args, **kwargs):
        pass

    def log_dict(self, *args, **kwargs):
        return {}
