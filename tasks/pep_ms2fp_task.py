from __future__ import annotations

from .base_task import Task
import torch
import numpy as np
import pandas as pd
#from test2 import calculate_fragment_ions_vectorized
import sys
sys.path.append("/global/home/lapj/materials")
from mass_scale import Scale
scale = Scale()
sys.path.append("/global/hdd/compms01/foundation/MassiveKB")
from enumerate_tokens import partition_modified_sequence

#massmap = pd.read_csv("/global/hdd/compms01/foundation/MassiveKB/masses.tsv", sep='\t')
massmap = pd.read_csv("/global/hdd/compms01/foundation/MassiveKB/masses.tsv", sep="\t", header=None).set_index(0).to_dict()[1]

def build_dictionary(ion_types=['b', 'y'], max_ion_length=30, max_ion_charge=3, include_precursor=True):
    dictionary = {"annotation": [], "ion_type": [], "ion_type_int": [], "length": [], "charge": [], "index": []}
    index = 0
    for C in range(1, max_ion_charge+1, 1):
        for L in range(1, max_ion_length, 1):
            for i, I in enumerate(ion_types):
                ION = f"{I}{L}^{C}"
                dictionary['annotation'].append(ION)
                dictionary["ion_type"].append(I)
                dictionary["ion_type_int"].append(i)
                dictionary["length"].append(L)
                dictionary["charge"].append(C)
                dictionary["index"].append(index)
                index += 1
    
    if include_precursor:
        dictionary['annotation'].append("p")
        dictionary['ion_type'].append('p')
        dictionary['ion_type_int'].append(len(ion_types))
        dictionary['length'].append(0)
        dictionary['charge'].append(0)
        dictionary['index'].append(index)


    df = pd.DataFrame(dictionary).set_index('annotation')
    return df


class PepMS2FP(Task):
    def __init__(
        self,
        binsz=0.1,
        mzlims=[0, 2000],
        ion_types=['b', 'y'],
        max_ion_length=30,
        max_ion_charge=3,
        basic_charge_only=False,
        **kwargs
    ):
        super().__init__('both')
        self.binsz = binsz
        self.mzlims = mzlims
        self.totbins = int(np.floor((mzlims[1] - mzlims[0]) / binsz))
        self.bin_edges = torch.linspace(mzlims[0], mzlims[1], self.totbins)
        self.bin_centers = self.bin_edges[:-1] + binsz / 2.0

        self.max_ion_length = max_ion_length
        self.max_ion_charge = max_ion_charge
        self.iondf = build_dictionary(ion_types, max_ion_length, max_ion_charge)
        self.basic_charge_only = basic_charge_only

    def inptarg(self, batch):
        inp = {
            'intseq': batch['intseq'],
            'charge': batch['charge'],
        }

        frag = calculate_fragment_ions_vectorized(
            batch['modified_sequence'],
            batch['charge'].cpu().numpy(),
            scale,
            self.max_ion_length - 1,  # lengths 1..max_ion_length-1, same as iondf
            self.max_ion_charge,
            flatten=False,
            tokenizer=partition_modified_sequence,
            token_masses=massmap,
            basic_charge_only=self.basic_charge_only,
        )
        # (B, 2, K, Z) -> (B, Z, K, 2) -> (B, Z*K*2): same order as self.iondf
        # i.e. index = (charge-1)*K*2 + (length-1)*2 + ion_type  (b=0, y=1)
        mz = np.where(frag['valid'], frag['mz'], 0.0).transpose(0, 3, 2, 1)
        mz = mz.reshape(mz.shape[0], -1)
        if 'p' in self.iondf.index:
            # Single precursor ion (full length, precursor charge), last column of iondf
            mz = np.concatenate([mz, frag['precursor_mz'][:, None]], axis=1)
        masses = torch.tensor(mz, dtype=torch.float32)

        # One-hot (batch, m/z bin, ion): 1 where ion j of peptide b falls in that bin.
        # Ions that don't exist (m/z == 0) or fall outside mzlims are left all-zero.
        present = (masses > self.mzlims[0]) & (masses < self.mzlims[1])
        bins = torch.floor((masses - self.mzlims[0]) / self.binsz).long().clamp(0, self.totbins - 1)
        b_idx, ion_idx = present.nonzero(as_tuple=True)
        ion_bins = torch.zeros(masses.shape[0], self.totbins, masses.shape[1], dtype=torch.uint8)
        ion_bins[b_idx, bins[b_idx, ion_idx], ion_idx] = 1
        self.target = ion_bins

        return inp

    def loss(self, prediction):
        target = self.target.float().to(prediction.device)
        loss = torch.nn.functional.binary_cross_entropy(prediction, target, reduction="none")
        return loss

    def log_dict(self):
        return {}

import re
from dataclasses import dataclass
from typing import Mapping, Sequence
import sys

import numpy as np

PROTON_MASS = 1.007276466621
H2O_MASS = 18.010564684
NH3_MASS = 17.026549101

TOKEN_PATTERN = re.compile("([A-Z]{0,1}[+-]?[0-9]*[.]?[0-9]+)")


@dataclass
class VectorizedFragmentIons:
    peptide_idx: np.ndarray   # (N,) int32
    ion_type_idx: np.ndarray  # (N,) uint8  (0 = b, 1 = y)
    length: np.ndarray        # (N,) int32  (1..K)
    charge: np.ndarray        # (N,) int32  (1..Z)
    neutral_mass: np.ndarray  # (N,) float64
    mz: np.ndarray            # (N,) float64


def tokenize_peptide(peptide: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    while pos < len(peptide):
        match = TOKEN_PATTERN.match(peptide, pos)
        if not match:
            raise ValueError(f"Invalid token at position {pos} in '{peptide}'")
        residue, mod = match.groups()
        tokens.append(f"{residue}[{mod}]" if mod else residue)
        pos = match.end()
    return tokens

def calculate_fragment_ions_vectorized(
    peptides: Sequence[str],
    charges: np.array,
    scale: object,
    max_length: int,
    max_charge: int,
    include_neutral_loss: str | None = None,
    flatten: bool = True,
    tokenizer = None,
    token_masses: dict = None,
    basic_charge_only: bool = False,
) -> VectorizedFragmentIons | dict[str, np.ndarray]:
    """Vectorized b/y fragment ion mass & m/z calculation across a batch of peptides.

    If basic_charge_only, a fragment is only valid at the single charge given by its basic
    residues: #RHK + 1 for b-ions, #RHK for y-ions (so y-ions without R/H/K are never valid).
    This applies on top of the usual limits (z <= precursor charge and z <= max_charge).
    """
    if max_length < 1:
        raise ValueError("max_length must be >= 1")
    if max_charge < 1:
        raise ValueError("max_charge must be >= 1")

    mass_table: Mapping[str, float] = scale.mass  # type: ignore[attr-defined]
    loss_mass = {"H2O": H2O_MASS, "NH3": NH3_MASS, None: 0.0}[include_neutral_loss]

    tokenizer = tokenizer or tokenize_peptide
    token_masses = token_masses if token_masses is not None else mass_table

    # Per-peptide residue masses. Leading terminal-modification tokens (e.g. "+42.011",
    # "+43.006", "-17.027") are not residues: fold their mass into the first residue.
    residue_masses = []
    residue_basic = []  # 1 where the residue is R, H or K (modified or not)
    for p in peptides:
        toks = tokenizer(p)
        nterm = 0.0
        while toks and toks[0][0] in "+-":
            nterm += token_masses[toks.pop(0)]
        rm = [token_masses[t] for t in toks]
        if rm:
            rm[0] += nterm
        residue_masses.append(rm)
        residue_basic.append([t[0] in "RHK" for t in toks])

    lengths = np.array([len(r) for r in residue_masses], dtype=np.int32)
    P = len(residue_masses)
    L = int(lengths.max()) if P else 0
    K = max_length
    Z = max_charge
    # Fragment charge may not exceed the precursor charge (capped at max_charge)
    prec_charge = np.clip(np.asarray(charges).reshape(-1), 1, max_charge)  # (P,)

    # (P, L) padded mass matrix
    masses = np.zeros((P, L), dtype=np.float64)
    for i, rm in enumerate(residue_masses):
        masses[i, : len(rm)] = rm

    # Prefix sums: (P, L)
    prefix = np.cumsum(masses, axis=1)
    totals = masses.sum(axis=1, keepdims=True)  # (P, 1)

    # Fragment lengths k = 1..K -> indices 0..K-1
    k_idx = np.arange(K, dtype=np.int32)          # (K,)
    p_idx = np.arange(P, dtype=np.int32)[:, None] # (P, 1)

    # Valid b/y mask: length k must be <= peptide_length - 1 (and peptide_length >= 2)
    valid_k = (k_idx[None, :] < (lengths[:, None] - 1)) & (k_idx[None, :] < L)  # (P, K)

    # b-ion neutral masses: (P, K)
    safe_k = np.minimum(k_idx[None, :], max(L - 1, 0))
    b_neutral = np.take_along_axis(prefix, safe_k, axis=1) - loss_mass

    # y-ion neutral masses: sum of last k residues + H2O
    # For peptide length n, last k residues = totals - prefix[:, n - k - 1] (0 if n - k == 0)
    y_cut_idx = lengths[:, None] - k_idx[None, :] - 2  # (P, K)
    y_prefix_before = np.where(
        y_cut_idx >= 0,
        np.take_along_axis(prefix, np.clip(y_cut_idx, 0, max(L - 1, 0)), axis=1),
        0.0,
    )
    y_neutral = (totals - y_prefix_before) + H2O_MASS - loss_mass

    # Stack into (P, 2, K) where axis 1 is [b, y]
    neutral = np.stack([b_neutral, y_neutral], axis=1)

    # Precursor [M+zH]z+ at the peptide's own (uncapped) precursor charge: (P,)
    z_prec = np.maximum(np.asarray(charges, dtype=np.float64).reshape(-1), 1.0)
    precursor_mz = (totals[:, 0] + H2O_MASS + z_prec * PROTON_MASS) / z_prec

    # Charges z = 1..Z -> (1, 1, 1, Z)
    charges = np.arange(1, Z + 1, dtype=np.float64)[None, None, None, :]
    mz = (neutral[..., None] + charges * PROTON_MASS) / charges  # (P, 2, K, Z)
    neutral_bcast = np.broadcast_to(neutral[..., None], mz.shape)

    # Validity mask across (P, 2, K, Z): fragment exists and z <= precursor charge
    valid_z = np.arange(1, Z + 1)[None, :] <= prec_charge[:, None]  # (P, Z)
    valid = np.broadcast_to(valid_k[:, None, :, None] & valid_z[:, None, None, :], mz.shape)

    if basic_charge_only:
        # Count R/H/K per fragment, using the same prefix-sum indexing as the masses
        basic = np.zeros((P, L), dtype=np.int32)
        for i, rb in enumerate(residue_basic):
            basic[i, : len(rb)] = rb
        basic_prefix = np.cumsum(basic, axis=1)
        b_basic = np.take_along_axis(basic_prefix, safe_k, axis=1)
        y_basic_before = np.where(
            y_cut_idx >= 0,
            np.take_along_axis(basic_prefix, np.clip(y_cut_idx, 0, max(L - 1, 0)), axis=1),
            0,
        )
        y_basic = basic.sum(axis=1, keepdims=True) - y_basic_before
        required_z = np.stack([b_basic + 1, y_basic], axis=1)  # (P, 2, K)
        valid = valid & (required_z[..., None] == np.arange(1, Z + 1))

    if not flatten:
        return {
            "neutral_mass": neutral_bcast,
            "mz": mz,
            "valid": valid,
            "precursor_mz": precursor_mz,
        }

    p_grid, ion_grid, k_grid, z_grid = np.where(valid)
    return VectorizedFragmentIons(
        peptide_idx=p_grid.astype(np.int32),
        ion_type_idx=ion_grid.astype(np.uint8),
        length=(k_grid + 1).astype(np.int32),
        charge=(z_grid + 1).astype(np.int32),
        neutral_mass=neutral_bcast[p_grid, ion_grid, k_grid, z_grid],
        mz=mz[p_grid, ion_grid, k_grid, z_grid],
    )

