"""
Peptide-encoder evaluation: does embedding similarity track edit distance?

For every unique peptide in the evaluation set (each one is a "query"), compare
its embedding against every other peptide's embedding and against every other
peptide's sequence. A good peptide encoder puts sequences with a low edit
distance close together and sequences with a high edit distance far apart.

Per-query metrics (written to parquet, one row per query peptide):
  spearman       Spearman rank correlation between cosine similarity and
                 -edit_distance over all other peptides. +1 means the
                 embedding ranking matches the edit-distance ranking exactly.
  spearman_norm  Same, but the edit distance is divided by max(len_q, len_r)
                 first, so long peptides are not penalized just for being long.
  nn_ed          Mean edit distance of the top-k embedding neighbors.
  oracle_ed      Mean edit distance of the k sequences with the lowest edit
                 distance (the best any encoder could do).
  rand_ed        Mean edit distance to all other peptides (chance level).

The global profile (mean cosine similarity at each edit distance) is written to
a TSV next to the parquet file. It should fall steadily as edit distance rises.

Edit distance is computed over tokens, not characters, so a modified residue
such as 'N+0.984' counts as a single token, the same way the encoder sees it.

Charge: encoders built with `use_charge=True` take the precursor charge
alongside the sequence, so the embedding of a peptide depends on the charge it
was observed at. In that case the unit of evaluation is the (sequence, charge)
pair rather than the sequence alone -- the same peptide seen at 2+ and 3+ gives
two rows, which sit at edit distance 0 from each other. With a charge-agnostic
encoder the unit is the sequence, exactly as before.

Streaming: the dataloader is walked once, and each batch is tokenized and
embedded as it arrives -- no pass that collects the whole split first. Replicate
rows are resolved afterwards, by keeping the first of every repeated peptide.
The per-query metrics are defined against *all other* peptides, so they
cannot be finalized until every peptide has been seen; what accumulates during
the walk is the embedding bank (N x units floats) plus the padded token ids,
which is small. The pairwise stage then runs in blocks of `query_batch_size`
queries against the full reference set, so its peak memory is about
query_batch_size x N x (max_len+1) x 4 bytes for each DP row tensor.
"""
import os
import inspect
import numpy as np
import torch as th
import pandas as pd
from scipy.stats import rankdata
from tqdm import tqdm
import scripts.generate_embeddings as ge
import sys
if "/global/home/lapj/unpaired_rosetta" not in sys.path:
    sys.path.append("/global/home/lapj/unpaired-rosetta")
from unpaired_rosetta.geometry import cka, mutual_knn

F = th.nn.functional

def tokenize_peptides(sequences, tokenizer, dic, max_seq=40, verbose=True, return_index=False):
    """Tokenize modified sequences into padded integer tensors, exactly as
    loaders/loader_hf.map_fn does (truncate to max_seq, pad with 'X').
    Peptides containing tokens missing from the dictionary are dropped.

    return_index=True additionally returns the positions in `sequences` that
    survived, so parallel arrays (charge, ...) can be filtered the same way.
    """
    keep, ints, lens, index = [], [], [], []
    for position, seq in enumerate(sequences):
        toks = tokenizer(seq)[:max_seq]
        if any(t not in dic for t in toks):
            continue
        keep.append(seq)
        index.append(position)
        ints.append([dic[t] for t in toks] + (max_seq - len(toks)) * [dic['X']])
        lens.append(len(toks))
    unknown = len(sequences) - len(keep)
    if unknown and verbose:
        print(f"pep_eval: dropped {unknown} peptides with tokens not in the dictionary")

    out = (np.array(keep),
           th.tensor(ints, dtype=th.long).reshape(len(keep), max_seq),
           th.tensor(lens, dtype=th.long))

    return out + (np.array(index, dtype=np.int64),) if return_index else out


def peptide_keys(sequences, charges=None):
    """Identity of each row. With charge, a peptide is the (modified_sequence,
    charge) pair -- the encoder's embedding depends on the charge, so the same
    sequence at 2+ and 3+ is two distinct inputs. Without it, the
    modified_sequence alone, which collapses replicate spectra to one row."""
    frame = {'sequence': np.asarray(sequences)}
    if charges is not None:
        frame['charge'] = np.asarray(charges)

    return pd.DataFrame(frame)


def stream_peptide_batches(dataobj, split='val', max_peptides=None, max_seq=40, use_charge=False):
    """Walk the dataloader once and yield one tokenized batch at a time, whole:
    every row is yielded, replicate spectra included. Nothing here decides what
    reaches the encoder -- duplicates are resolved after the walk, by keeping
    the first row of each repeated peptide.

    Tokenization happens here rather than in the loader because eval sets whose
    keys.tsv lacks a sequence_key never get an 'intseq' column.

    Yields (sequences: ndarray[str], intseq: LongTensor[B, max_seq],
            lengths: LongTensor[B], charge: IntTensor[B] or None). Stops once
    `max_peptides` distinct peptides have gone by.
    """
    seen = None if max_peptides is None else set()
    dropped = 0
    pbar = tqdm(dataobj.dataloader[split], leave=False, desc="Peptide eval")
    for batch in pbar:
        sequences = [str(seq) for seq in batch['modified_sequence']]
        charges = batch['charge'].to(th.int32) if use_charge else None
        if use_charge and len(charges) != len(sequences):
            raise ValueError(
                f"charge has {len(charges)} entries but the batch holds "
                f"{len(sequences)} peptides"
            )

        kept, intseq, lengths, index = tokenize_peptides(
            sequences, dataobj.tokenizer, dataobj.amod_dic, max_seq,
            verbose=False, return_index=True,
        )
        dropped += len(sequences) - len(kept)
        charges = charges[index] if use_charge else None
        if len(kept):
            yield kept, intseq, lengths, charges

        if seen is not None:
            seen.update(zip(kept, charges.tolist()) if use_charge else kept)
            if len(seen) >= max_peptides:
                break

    if dropped:
        print(f"pep_eval: dropped {dropped} peptides with tokens not in the dictionary")


def compute_peptide_embeddings(encoder, intseq, device, batch_size=512, charge=None):
    """Run the encoder in eval mode (dropout off, so the embedding is
    deterministic) and return one pooled vector per peptide, on CPU.

    `charge` (IntTensor[N], 1-based) is passed to the encoder when given; leave
    it None for encoders built without `use_charge`.

    Encoders whose forward takes a `pool` argument are asked for `pool=True`:
    MS2Encoder defaults to the per-residue features its PepMS2 head consumes, so
    without this the embedding would come back as (B, seq_len, units) and the
    cosine-similarity stage would fail on a 3-D tensor.
    """
    try:
        wants_pool = 'pool' in inspect.signature(encoder.forward).parameters
    except (TypeError, ValueError):
        wants_pool = False

    was_training = encoder.training
    encoder.eval()
    out = []
    with th.no_grad():
        for start in range(0, len(intseq), batch_size):
            batch = intseq[start:start + batch_size].to(device)
            kwargs = {} if charge is None else {
                'charge': charge[start:start + batch_size].to(device).long()
            }
            if wants_pool:
                kwargs['pool'] = True
            emb = encoder(intseq=batch, **kwargs)['emb']
            if emb.ndim != 2:
                raise ValueError(
                    f"{type(encoder).__name__} returned an embedding of shape "
                    f"{tuple(emb.shape)}; pep_eval needs one vector per peptide, "
                    f"i.e. (batch, units). Give its forward a `pool` argument, as "
                    f"MS2Encoder and SimCSEEncoder have."
                )
            out.append(emb.float().cpu())
    if was_training:
        encoder.train()

    return th.cat(out, dim=0)


def levenshtein_block(a, la, b, lb):
    """Token-level Levenshtein distance between every row of `a` and every
    row of `b`.

    a: LongTensor[Q, La], la: LongTensor[Q]  (padded query sequences + lengths)
    b: LongTensor[N, Lb], lb: LongTensor[N]  (padded reference sequences + lengths)
    returns IntTensor[Q, N]

    This is the standard Wagner-Fischer DP, vectorized over all Q x N pairs at
    once. Each DP row i is computed in one shot: substitutions and deletions
    only depend on row i-1, and the insertion recurrence
    D[i][j] = min(tmp[j], D[i][j-1] + 1) has the closed form
    D[i][j] = j + cummin_k<=j(tmp[k] - k). Padding past a sequence's length
    never affects prefix distances, so we just read D[la][lb] for each pair.
    """
    Q, La = a.shape
    N, Lb = b.shape
    dev = a.device
    j = th.arange(Lb + 1, device=dev, dtype=th.int32)

    prev = j[None, None].expand(Q, N, Lb + 1).contiguous()
    out = lb[None].expand(Q, N).to(th.int32).clone()        # la == 0 case
    gather_idx = lb[None, :, None].expand(Q, N, 1)

    for i in range(1, La + 1):
        cost = (a[:, None, i - 1, None] != b[None]).to(th.int32)   # (Q, N, Lb)
        best = th.minimum(prev[..., :-1] + cost, prev[..., 1:] + 1)
        first = th.full((Q, N, 1), i, device=dev, dtype=th.int32)
        tmp = th.cat([first, best], dim=-1)
        cur = th.cummin(tmp - j, dim=-1).values + j
        done = (la == i)
        if done.any():
            out[done] = cur[done].gather(-1, gather_idx[done]).squeeze(-1)
        prev = cur

    return out


def _rowwise_spearman(x, y):
    """Spearman correlation of each row of x with the same row of y, with
    average ranks for ties (edit distances have lots of ties)."""
    rx = rankdata(x, axis=1)
    ry = rankdata(y, axis=1)
    rx -= rx.mean(1, keepdims=True)
    ry -= ry.mean(1, keepdims=True)
    denom = np.sqrt((rx**2).sum(1) * (ry**2).sum(1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return (rx * ry).sum(1) / denom


def evaluate_peptide_similarity(
    encoder, dataobj, output_path,
    split='val', max_peptides=None, top_k=10,
    query_batch_size=128, embed_batch_size=512,
    seed=0, device=None, max_seq=40, use_charge=None,
):
    """Embed every unique peptide in `split` and, for each one, measure how
    well cosine similarity to all other peptides agrees with edit distance.

    The dataloader is streamed: each batch is deduplicated, tokenized and run
    through the encoder as it arrives, and only the embeddings and token ids are
    kept. The pairwise stage then runs over that bank in query blocks, because
    each query's metrics are defined against every other peptide and so cannot
    be finalized before the split has been walked.

    use_charge: pass the precursor charge to the encoder, which makes the unit
        of evaluation the (sequence, charge) pair. None (default) reads the
        encoder's own `use_charge` attribute, so charge-aware encoders get it
        automatically and charge-agnostic ones do not.
    seed: unused, kept for call-site compatibility.

    Writes per-query results to `output_path` (parquet) and the global
    similarity-vs-edit-distance profile to `<output_path stem>_profile.tsv`.
    Returns a dict of summary scalars (suitable for wandb.log).
    """
    device = device or next(encoder.parameters()).device
    if use_charge is None:
        use_charge = bool(getattr(encoder, 'use_charge', False))

    # Stream: collect a batch, embed it, accumulate; never hold the whole split
    seq_blocks, int_blocks, len_blocks, chg_blocks, emb_blocks = [], [], [], [], []
    for sequences, intseq, lengths, charge in stream_peptide_batches(
        dataobj, split, max_peptides, max_seq, use_charge
    ):
        emb_blocks.append(compute_peptide_embeddings(
            encoder, intseq, device, embed_batch_size, charge
        ))
        seq_blocks.append(sequences)
        int_blocks.append(intseq)
        len_blocks.append(lengths)
        if use_charge:
            chg_blocks.append(charge)

    assert emb_blocks, f"No peptides found in split '{split}'"
    sequences = np.concatenate(seq_blocks)
    intseq = th.cat(int_blocks, dim=0)
    lengths = th.cat(len_blocks, dim=0)
    charges = th.cat(chg_blocks, dim=0).numpy() if use_charge else None
    emb = th.cat(emb_blocks, dim=0)
    del seq_blocks, int_blocks, len_blocks, chg_blocks, emb_blocks

    # One row per peptide: keep the first of every repeated entry, then cap
    keep = np.flatnonzero(~peptide_keys(sequences, charges).duplicated().values)
    if max_peptides is not None:
        keep = keep[:max_peptides]
    sequences = sequences[keep]
    charges = charges[keep] if use_charge else None
    keep = th.from_numpy(keep)
    intseq, lengths, emb = intseq[keep], lengths[keep], emb[keep]

    N = len(sequences)
    assert N > top_k, f"Need more than top_k={top_k} unique peptides, got {N}"

    ref = F.normalize(emb.to(device), dim=-1)
    lengths_d = lengths.to(device)
    Lmax = int(lengths.max())
    seqs_d = intseq[:, :Lmax].to(device)

    max_ed = Lmax
    profile_sum = np.zeros(max_ed + 1, dtype=np.float64)
    profile_cnt = np.zeros(max_ed + 1, dtype=np.int64)

    records = {k: [] for k in [
        'spearman', 'spearman_norm', 'nn_ed', 'oracle_ed', 'rand_ed', 'nn1_ed', 'nn1_sequence', 
    ]}
    records_list = {k: [] for k in [
        'top_cs', 'bot_cs', 'top_sequence', 'bot_sequence',
    ]}

    for start in tqdm(range(0, N, query_batch_size), leave=False, desc="Pairwise metrics"):
        end = min(start + query_batch_size, N)
        Q = end - start
        q_len = lengths_d[start:end]
        
        # Similarity
        sim = ref[start:end] @ ref.T # (Q, N)
        top_sims, top_inds = th.topk(sim, top_k+1)
        bot_sims, low_inds = th.topk(-sim, top_k)
        
        # Levenshtein
        ed = levenshtein_block(seqs_d[start:end, :int(q_len.max())], q_len, seqs_d, lengths_d)
        norm_ed = ed.float() / th.maximum(q_len[:, None], lengths_d[None]).clamp(min=1)

        # Drop each query's comparison with itself
        keep = th.ones(Q, N, dtype=th.bool, device=device)
        keep[th.arange(Q), th.arange(start, end)] = False
        sim_k = sim[keep].view(Q, N - 1)
        ed_k = ed[keep].view(Q, N - 1)
        ned_k = norm_ed[keep].view(Q, N - 1)
        ref_idx = th.arange(N, device=device)[None].expand(Q, N)[keep].view(Q, N - 1)

        # Global profile: mean similarity at each edit distance
        ed_flat = ed_k.flatten()
        profile_sum += th.bincount(ed_flat, weights=sim_k.flatten().double(), minlength=max_ed + 1).cpu().numpy()[:max_ed + 1]
        profile_cnt += th.bincount(ed_flat, minlength=max_ed + 1).cpu().numpy()[:max_ed + 1]

        # Retrieval view: edit distance of embedding neighbors vs the best possible
        nn_idx = sim_k.topk(top_k, dim=1).indices
        nn_ed = ed_k.gather(1, nn_idx).float()
        oracle_ed = ed_k.float().topk(top_k, dim=1, largest=False).values

        sim_np, ed_np, ned_np = sim_k.cpu().numpy(), ed_k.cpu().numpy(), ned_k.cpu().numpy()
        records['spearman'].append(_rowwise_spearman(sim_np, -ed_np))
        records['spearman_norm'].append(_rowwise_spearman(sim_np, -ned_np))
        records['nn_ed'].append(nn_ed.mean(1).cpu().numpy())
        records['oracle_ed'].append(oracle_ed.mean(1).cpu().numpy())
        records['rand_ed'].append(ed_k.float().mean(1).cpu().numpy())
        records['nn1_ed'].append(nn_ed[:, 0].cpu().numpy().astype(np.int32))
        records['nn1_sequence'].append(sequences[ref_idx.gather(1, nn_idx[:, :1]).squeeze(1).cpu().numpy()])
        records_list['top_cs'].extend(top_sims[:,1:].cpu().tolist())
        records_list['top_sequence'].extend(np.take(sequences, top_inds[:,1:].cpu().numpy()).tolist())
        records_list['bot_cs'].extend((-1*bot_sims).cpu().tolist())
        records_list['bot_sequence'].extend(np.take(sequences, low_inds.cpu().numpy()).tolist())

    df = pd.DataFrame({'sequence': sequences, 'length': lengths.numpy()} |
                      ({'charge': charges} if use_charge else {}) |
                      {k: np.concatenate(v) for k, v in records.items()} |
                      records_list)
    df.to_parquet(output_path, index=False)

    present = profile_cnt > 0
    profile = pd.DataFrame({
        'edit_distance': np.arange(max_ed + 1)[present],
        'mean_cosine': profile_sum[present] / profile_cnt[present],
        'pairs': profile_cnt[present],
    })
    profile.to_csv(os.path.splitext(output_path)[0] + "_profile.tsv", sep='\t', index=False)

    # Fraction of the gap between chance and oracle that the encoder closes:
    # 1 = neighbors are as close in edit distance as possible, 0 = random.
    gap = (df['rand_ed'] - df['oracle_ed']).clip(lower=1e-6)
    closure = ((df['rand_ed'] - df['nn_ed']) / gap).clip(-1, 1)

    summary = {
        'pep_spearman_mean': float(np.nanmean(df['spearman'])),
        'pep_spearman_median': float(np.nanmedian(df['spearman'])),
        'pep_spearman_norm_mean': float(np.nanmean(df['spearman_norm'])),
        f'pep_nn{top_k}_ed': float(df['nn_ed'].mean()),
        f'pep_oracle{top_k}_ed': float(df['oracle_ed'].mean()),
        'pep_rand_ed': float(df['rand_ed'].mean()),
        'pep_gap_closure': float(closure.mean()),
        'pep_num_peptides': int(N),
    }
    if use_charge:
        summary['pep_num_sequences'] = int(df['sequence'].nunique())

    return summary, profile


def format_summary(summary, profile, max_rows=12):
    lines = [", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in summary.items())]
    lines.append("  ED  mean_cos   pairs")
    for _, r in profile.head(max_rows).iterrows():
        lines.append(f"  {int(r.edit_distance):2d}  {r.mean_cosine:8.4f}  {int(r.pairs):>9,}")
    return "\n".join(lines)

def calculate_peptide_cka(
    encoder,
    loader,
    dataset,
    spectra_model_path="/global/hdd/compms01/foundation/saved_models/2026-11-03_07-17-16",
    batch_size=1000,
    max_seq=40,
    out_dir="pep_eval",
):
    device = next(encoder.parameters()).device
    use_charge = bool(getattr(encoder, 'use_charge', False))
    
    dset = pd.read_parquet(dataset)
    dset = dset.drop_duplicates("modified_sequence")
    #sequences = dset['modified_sequence'].to_list()
    #kept, intseq, lengths, index = tokenize_peptides(
    #    sequences,
    #    loader.tokenizer, loader.amod_dic, max_seq,
    #    verbose=False, return_index=True,
    #)
    
    #if not os.path.exists(os.path.join(out_dir, "spectral_embeddings.pt")):
    spectra_encoder, se_dict = ge.LM.load_encoder(spectra_model_path, silent=True)
    spectral_embeddings = ge.compute_spectral_embeddings(spectra_encoder, dset, out_path=f"{out_dir}/spectral_embeddings.pt", return_tensor=True)
    spectral_embeddings = F.normalize(spectral_embeddings, dim=1)

    peptide_embeddings = ge.compute_peptide_embeddings(encoder, dset, encoder.dictionary, out_path=os.path.join(out_dir, "peptide_embeddings.pt"), return_tensor=True)
    peptide_embeddings = F.normalize(peptide_embeddings, dim=1)
    
    #idx = np.random.perm(np.arange(len(dset)))
    #tr = idx[:-5000]
    Xc = spectral_embeddings - spectral_embeddings.mean(dim=0, keepdim=True)
    Xc /= Xc.norm(dim=1, keepdim=True)
    Yc = peptide_embeddings - peptide_embeddings.mean(dim=0, keepdim=True)
    Yc /= Yc.norm(dim=1, keepdim=True)

    CKA = cka(Xc, Yc)

    return {'cka': CKA}
