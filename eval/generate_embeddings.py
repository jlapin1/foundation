import torch
from glob import glob
import pandas as pd
import loaders.load_model as LM
from loaders.loader_hf import partition_modified_sequence
from tqdm import tqdm
import numpy as np
import mmap
from torch.serialization import skip_data, set_default_mmap_options
from torch._subclasses.fake_tensor import FakeTensorMode
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def top_n_peaks(mz_arrays, intensity_arrays, top=100):
    batch_size = len(mz_arrays)
    allmz = np.zeros((batch_size, top))
    allint = np.zeros((batch_size, top))
    for i, (mza, inta) in enumerate(zip(mz_arrays, intensity_arrays)):
        argsort = np.argsort(-inta)[:top]
        mza_ = mza[argsort]
        inta_ = inta[argsort]
        argsort = np.argsort(mza_)
        mza_ = mza_[argsort]
        inta_ = inta_[argsort]
        inta_ = inta_ / max(inta_)

        allmz[i, :len(mza_)] = mza_
        allint[i, :len(inta_)] = inta_

    allmz = torch.tensor(allmz)
    allint = torch.tensor(allint)
    x = torch.stack([allmz, allint]).permute(1,2,0).type(torch.float32)

    return x

def compute_spectral_embeddings(encoder, dataframe, out_path, batch_size=1000, top_peaks=100, emb_type='emb', return_tensor=False):
    """
    Encode every spectrum in `dataframe` and stream the embeddings to `out_path` (.pt).

    The file holds {'embeddings': Tensor[len(dataframe), emb_dim]}, row i matching
    dataframe.iloc[i]. Only one batch is ever held in memory: a skeleton .pt with
    the full tensor shape is written without data, then memory-mapped (MAP_SHARED)
    and filled in batch by batch. Read it back lazily with
        torch.load(out_path, mmap=True)['embeddings']
    """
    total_length = len(dataframe)
    total_steps  = total_length // batch_size
    total_steps += 0 if total_length % batch_size == 0 else 1
    pbar = tqdm(range(total_steps), leave=False)

    out_emb = [] if return_tensor else None
    for step in pbar:
        start_iloc = step*batch_size
        end_iloc = min((step+1)*batch_size, total_length)
        section = dataframe.iloc[start_iloc : end_iloc]
        x = top_n_peaks(section['mz_array'].tolist(), section['intensity_array'].tolist(), top=top_peaks)
        batch = {
            'x': x.to(device),
            'charge': torch.tensor(section['precursor_charge'].to_numpy(), dtype=torch.int32, device=device),
            'mass': torch.tensor(section['precursor_mass'].to_numpy(), dtype=torch.float32, device=device),
        }
        with torch.no_grad():
            emb = encoder(**batch)[emb_type][:,0]

        if out_emb is None:
            # First batch tells us the embedding dim/dtype: write an empty skeleton
            # file of the final size (no data, no RAM), then mmap it writable.
            with FakeTensorMode():
                #skeleton = {'embeddings': torch.empty(total_length, emb.shape[1], dtype=emb.dtype)}
                skeleton = torch.empty(total_length, emb.shape[1], dtype=emb.dtype)
            with skip_data(materialize_fake_tensors=True):
                torch.save(skeleton, out_path)
            with set_default_mmap_options(mmap.MAP_SHARED):
                out_emb = torch.load(out_path, mmap=True, weights_only=True)#['embeddings']
        
        if return_tensor:
            out_emb.append(emb.cpu())
        else:
            out_emb[start_iloc:end_iloc] = emb.cpu()
    
    if return_tensor:
        return torch.cat(out_emb, dim=0)

    # Dropping the last reference unmaps the file; the kernel flushes dirty pages.
    del out_emb

def modseq2intseq(modified_sequence, dic, max_seq=40):
    intseqs = []
    for modseq in modified_sequence:
        tokenized_sequence = partition_modified_sequence(modseq)[:max_seq]
        peptide_length = len(tokenized_sequence)    
        intseq = torch.tensor([dic[m] for m in tokenized_sequence] + (max_seq-peptide_length)*[dic['X']], dtype=torch.int32)
        intseqs.append(intseq)
    return torch.stack(intseqs)

def compute_peptide_embeddings(encoder, dataframe, dic, out_path, batch_size=1000, emb_type='emb', return_tensor=False):
    """
    Encode every spectrum in `dataframe` and stream the embeddings to `out_path` (.pt).

    The file holds {'embeddings': Tensor[len(dataframe), emb_dim]}, row i matching
    dataframe.iloc[i]. Only one batch is ever held in memory: a skeleton .pt with
    the full tensor shape is written without data, then memory-mapped (MAP_SHARED)
    and filled in batch by batch. Read it back lazily with
        torch.load(out_path, mmap=True)['embeddings']
    """
    total_length = len(dataframe)
    total_steps  = total_length // batch_size
    total_steps += 0 if total_length % batch_size == 0 else 1
    pbar = tqdm(range(total_steps), leave=False)

    out_emb = [] if return_tensor else None
    for step in pbar:
        start_iloc = step*batch_size
        end_iloc = min((step+1)*batch_size, total_length)
        section = dataframe.iloc[start_iloc : end_iloc]
        
        x = modseq2intseq(section['modified_sequence'], dic, max_seq=40)
        
        batch = {
            'intseq': x.to(device),
            'charge': torch.tensor(section['precursor_charge'].to_numpy(), device=device),
            'pool': True,
        }
        with torch.no_grad():
            emb = encoder(**batch)[emb_type]

        if out_emb is None:
            # First batch tells us the embedding dim/dtype: write an empty skeleton
            # file of the final size (no data, no RAM), then mmap it writable.
            with FakeTensorMode():
                #skeleton = {'embeddings': torch.empty(total_length, emb.shape[1], dtype=emb.dtype)}
                skeleton = torch.empty(total_length, emb.shape[1], dtype=emb.dtype)
            with skip_data(materialize_fake_tensors=True):
                torch.save(skeleton, out_path)
            with set_default_mmap_options(mmap.MAP_SHARED):
                out_emb = torch.load(out_path, mmap=True, weights_only=True)#['embeddings']
        
        if return_tensor:
            out_emb.append(emb.cpu())
        else:
            out_emb[start_iloc:end_iloc] = emb.cpu()

    if return_tensor:
        return torch.cat(out_emb, dim=0)

    # Dropping the last reference unmaps the file; the kernel flushes dirty pages.
    del out_emb

if __name__ == "__main__":

    val_path = glob("/global/hdd/compms01/foundation/MassiveKB/parquet/processed/*val*")[0]
    val_path = glob("/global/hdd/compms01/foundation/kingdoms/parquet/all_ms2/Akkermansia_muciniphila.parquet")[0]
    val = pd.read_parquet(val_path)
    val = val[val['chimeric_sequence_tag'] != '']
    val = val[val['chimeric_sequence_tag'].map(lambda x: len(x.split('_'))==1)]
    val['modified_sequence'] = val['chimeric_sequence_tag']
    val = val.sample(10000)
    val.to_parquet("hold.parquet")
    
    ###########
    # Spectra #
    ###########
    
    if args.mode in [1,3]:
        model_path="/global/hdd/compms01/foundation/saved_models/2026-11-03_07-17-16"

        # Encoder
        encoder, encoder_dict = LM.load_encoder(model_path, vaemu=args.vaemu)

        encoder.eval()

        compute_spectral_embeddings(encoder, val, out_path="spectral_embeddings.pt")

    ############
    # Peptides #
    ############
    
    if args.mode in [2,3]:
        model_path = "biohub/esm2_t6_8M_UR50D"
        encoder, outdict = LM.load_encoder(model_path, vaemu=args.vaemu)
        dic = outdict['amod_dict']
        encoder.eval()
        
        compute_peptide_embeddings(encoder, val, dic, out_path="peptide_embeddings.pt", emb_type=args.emb_type)
