"""
Downstream evaluations run periodically during pretraining (PretrainModel.py).

Each function takes the run's `config` (and the data loader / denovo config
where needed) explicitly, instead of reading PretrainModel.py's globals.
"""
import os
import sys
import gc
import importlib
from glob import glob
from tasks.base_task import PEPTIDE_TASKS
import numpy as np
import wandb

from . import nn_eval, pep_eval

# Repo root (parent of this eval/ package); denovo_base/ lives here.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def turn_grad_on(encoder_model, grad_vector=None):
    if grad_vector is None:
        grad_vector = [True for m in encoder_model.parameters()]
    for parm, needs_grad in zip(encoder_model.parameters(), grad_vector):
        parm.requires_grad = needs_grad


################################################################################
#                    denovo_base evaluation (AR sequencing)                    #
################################################################################

def denovo_base_eval(encoder, dnconfig, svdir='./denovo_eval/'):
    """
    Snapshot `encoder`'s current weights into denovo_base's DenovoArObj
    (autoregressive de novo sequencing model) and train/evaluate it for 1
    epoch, as a sanity check on the encoder currently being pretrained.

    denovo_base (./denovo_base/) is a separate, standalone repo that expects
    to own the bare `models`/`utils` module names when it imports itself.
    Since the pretraining script already has its own `models`/`utils` loaded
    under those same names, they're stashed out of sys.modules for the
    duration of the import so denovo_base's copies don't clobber them.
    """
    needs_grad = [m.requires_grad for m in encoder.parameters()]
    denovo_base_dir = os.path.join(ROOT, "denovo_base")
    collide = lambda name: name == 'models' or name.startswith('models.') or name == 'utils'

    stashed = {name: sys.modules.pop(name) for name in list(sys.modules) if collide(name)}
    sys.path.insert(0, denovo_base_dir)
    try:
        model_runners = importlib.import_module("denovo_base.models.model_runners")
        rddir = svdir if dnconfig['prev_wts'] else None
        DS = model_runners.DenovoArObj(dnconfig, svdir=svdir, rddir=rddir, encoder_model=encoder)
        # Insert a snapshot of the current encoder's weights (a copy, so this
        # evaluation can't perturb the encoder actually being pretrained)
        DS.model.encoder.load_state_dict(encoder.state_dict())

        out = DS.TrainEval()
    finally:
        sys.path.remove(denovo_base_dir)
        for name in [n for n in sys.modules if collide(n)]:
            del sys.modules[name]
        sys.modules.update(stashed)
        del DS.data.dataloader['train']
        del DS.data.dataloader['test']
        gc.collect()
        turn_grad_on(encoder, grad_vector=needs_grad)

    return out[-1]


################################################################################
#                    nearest-neighbor evaluation (encoder embeddings)          #
################################################################################

def nearest_neighbor_eval(encoder, config, loader, svdir='./', write_every=False):
    """
    Encode the held-out test set with `encoder`'s current weights and, for
    each spectrum, write its top-n nearest neighbors (by pooled embedding
    similarity) to a parquet file under `svdir`/nn_eval/.
    """
    cfg = config['nn_eval']
    outdir = os.path.join(svdir, 'nn_eval')
    os.makedirs(outdir, exist_ok=True)
    if not write_every:
        for file in glob(os.path.join(outdir, "*.parquet")): os.remove(file)
    output_path = os.path.join(outdir, "step_%d.parquet" % encoder.global_step.item())

    out = nn_eval.evaluate_similarity(
        encoder, loader, output_path,
        top_n=cfg['top_n'], pooling=cfg['pooling'], metric=cfg['metric'],
        query_batch_size=cfg['query_batch_size'],
    )
    if config['log_wandb']: wandb.log({'nn_frac': np.mean(out)})

    return output_path


################################################################################
#              peptide similarity evaluation (peptide encoder)                 #
################################################################################

def peptide_tasks(encoder, config, loader, svdir='./', write_every=False):
    output_path = "None"
    pse_logs = cka_logs = {}
    if config['pep_eval']['similarity']['execute']:
        pse_outath, pse_logs = peptide_similarity_eval(encoder, config, loader, svdir=svdir)
    if config['pep_eval']['cka']['execute']:
        cka_outpath, cka_logs = peptide_cka_eval(encoder, config, loader)
    if config['log_wandb']:
        wandb.log({'global_step': encoder.global_step.item()} | pse_logs | cka_logs)
    return output_path

def peptide_similarity_eval(encoder, config, loader, svdir='./', write_every=False):
    """
    Embed every unique peptide in the validation set and measure, per peptide,
    how well cosine similarity to all other peptides tracks edit distance
    (Spearman). Writes per-peptide results to `svdir`/pep_eval/step_N.parquet
    and the similarity-vs-edit-distance profile to step_N_profile.tsv.
    """
    cfg = config['pep_eval']['similarity']
    outdir = os.path.join(svdir, 'pep_eval')
    os.makedirs(outdir, exist_ok=True)
    if not write_every:
        for file in glob(os.path.join(outdir, "step_*")): os.remove(file)
    output_path = os.path.join(outdir, "step_%d.parquet" % encoder.global_step.item())

    summary, profile = pep_eval.evaluate_peptide_similarity(
        encoder, loader, output_path,
        max_peptides=cfg['max_peptides'], top_k=cfg['top_k'],
        query_batch_size=cfg['query_batch_size'], seed=cfg['seed'],
    )
    #sys.stdout.write(f"\rPeptide eval @ Global step={encoder.global_step.item()}:\n{pep_eval.format_summary(summary, profile)}\n")
    logs = {key:value for key, value in summary.items() if key in ['pep_spearman_mean']}
    return output_path, logs

def peptide_cka_eval(encoder, config, loader):

    cfg = config['pep_eval']['cka']
    logdict = pep_eval.calculate_peptide_cka(
        encoder,
        loader,
        dataset=cfg['dataset'],
        batch_size=cfg['batch_size'],
    )
    return "pep_eval", logdict

def embedding_eval(encoder, config, loader, svdir='./'):
    """Dispatch to the evaluation that matches the encoder being pretrained."""
    if any(task in PEPTIDE_TASKS for task in config['tasks']):
        return peptide_tasks(encoder, config, loader, svdir=svdir)
        #if config['pep_eval']['execute']:
        #    return peptide_similarity_eval(encoder, config, loader, svdir=svdir)
    elif config['nn_eval']['execute'] and 'val' in loader.dataloader:
        return nearest_neighbor_eval(encoder, config, loader, svdir=svdir)
