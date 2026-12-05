# Copyright 2025 ByteDance and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
from pathlib import Path
from typing import Optional

from pxmeter.input_builder.model_inputs.alphafold3 import AlpahFold3Input
from pxmeter.input_builder.seq import Bond, Sequences

logger = logging.getLogger(__name__)


def _match_polymer_offset(ref_seq: str, tgt_seq: str) -> Optional[int]:
    """Return integer offset such that target_res_id = ref_res_id + offset, or None."""
    if not ref_seq or not tgt_seq:
        return None
    if ref_seq == tgt_seq:
        return 0
    if tgt_seq in ref_seq:
        pos = ref_seq.find(tgt_seq)
        if ref_seq.find(tgt_seq, pos + 1) == -1:
            return -pos
        return None
    if ref_seq in tgt_seq:
        pos = tgt_seq.find(ref_seq)
        if tgt_seq.find(ref_seq, pos + 1) == -1:
            return pos
        return None
    return None


def _chain_label(sequences: Sequences, chain_index: int) -> str:
    seq = sequences.sequences[chain_index]
    return seq.ori_chain_id or f"chain_{chain_index}"


def _valid_mapped_residue(
    ref_seq, tgt_seq, ref_res_id: int, tgt_res_id: int
) -> bool:
    if ref_seq.is_polymer():
        if not (1 <= ref_res_id <= len(ref_seq.sequence)):
            return False
        if not (1 <= tgt_res_id <= len(tgt_seq.sequence)):
            return False
        return ref_seq.sequence[ref_res_id - 1] == tgt_seq.sequence[tgt_res_id - 1]

    if not ref_seq.ccd_codes or not tgt_seq.ccd_codes:
        return False
    if not (1 <= ref_res_id <= len(ref_seq.ccd_codes)):
        return False
    if not (1 <= tgt_res_id <= len(tgt_seq.ccd_codes)):
        return False
    return ref_seq.ccd_codes[ref_res_id - 1] == tgt_seq.ccd_codes[tgt_res_id - 1]


def inherit_bonds_from_sequences(
    target: Sequences, reference: Sequences
) -> tuple[Sequences, list[dict]]:
    """
    Carry declared bonds from `reference` onto `target`, mapping chains and residues.

    Maps polymer chains by `(ori_chain_id, entity_type)` first and falls back to unique
    unmapped sequence matches; maps non-polymer chains by `(ori_chain_id, ccd_codes)`
    first and falls back to 1-to-1 unambiguous `ccd_codes` matches.
    """
    ref_to_tgt: dict[int, tuple[int, int]] = {}
    used_tgt_indices: set[int] = set()

    # Pass 1: exact ori_chain_id match for polymers and ligands
    tgt_by_chain_id = {
        seq.ori_chain_id: idx
        for idx, seq in enumerate(target.sequences)
        if seq.ori_chain_id is not None
    }
    for ref_idx, ref_seq in enumerate(reference.sequences):
        if ref_seq.ori_chain_id is None:
            continue
        tgt_idx = tgt_by_chain_id.get(ref_seq.ori_chain_id)
        if tgt_idx is None or tgt_idx in used_tgt_indices:
            continue
        tgt_seq = target.sequences[tgt_idx]
        if ref_seq.is_polymer() and tgt_seq.is_polymer():
            if ref_seq.entity_type != tgt_seq.entity_type:
                continue
            offset = _match_polymer_offset(ref_seq.sequence, tgt_seq.sequence)
            if offset is not None:
                ref_to_tgt[ref_idx] = (tgt_idx, offset)
                used_tgt_indices.add(tgt_idx)
        elif not ref_seq.is_polymer() and not tgt_seq.is_polymer():
            if (
                ref_seq.ccd_codes is not None
                and ref_seq.ccd_codes == tgt_seq.ccd_codes
            ):
                ref_to_tgt[ref_idx] = (tgt_idx, 0)
                used_tgt_indices.add(tgt_idx)

    # Pass 2: unique fallback for remaining unmapped polymer chains
    for ref_idx, ref_seq in enumerate(reference.sequences):
        if ref_idx in ref_to_tgt or not ref_seq.is_polymer():
            continue
        candidates: list[tuple[int, int]] = []
        for tgt_idx, tgt_seq in enumerate(target.sequences):
            if tgt_idx in used_tgt_indices or not tgt_seq.is_polymer():
                continue
            if ref_seq.entity_type != tgt_seq.entity_type:
                continue
            offset = _match_polymer_offset(ref_seq.sequence, tgt_seq.sequence)
            if offset is not None:
                candidates.append((tgt_idx, offset))
        if len(candidates) == 1:
            tgt_idx, offset = candidates[0]
            ref_to_tgt[ref_idx] = (tgt_idx, offset)
            used_tgt_indices.add(tgt_idx)

    # Pass 2: 1-to-1 fallback for remaining unmapped ligand chains
    unmapped_ref_ligs: dict[tuple[str, ...], list[int]] = {}
    for ref_idx, ref_seq in enumerate(reference.sequences):
        if ref_idx not in ref_to_tgt and not ref_seq.is_polymer() and ref_seq.ccd_codes:
            unmapped_ref_ligs.setdefault(ref_seq.ccd_codes, []).append(ref_idx)

    unmapped_tgt_ligs: dict[tuple[str, ...], list[int]] = {}
    for tgt_idx, tgt_seq in enumerate(target.sequences):
        if (
            tgt_idx not in used_tgt_indices
            and not tgt_seq.is_polymer()
            and tgt_seq.ccd_codes
        ):
            unmapped_tgt_ligs.setdefault(tgt_seq.ccd_codes, []).append(tgt_idx)

    for ccd_codes, ref_indices in unmapped_ref_ligs.items():
        tgt_indices = unmapped_tgt_ligs.get(ccd_codes, [])
        if len(ref_indices) == 1 and len(tgt_indices) == 1:
            ref_to_tgt[ref_indices[0]] = (tgt_indices[0], 0)
            used_tgt_indices.add(tgt_indices[0])

    existing_bonds: set[tuple[tuple[int, int, str], tuple[int, int, str]]] = set()
    for b in target.bonds:
        ep1 = (b.chain_index_1, b.res_id_1, b.atom_name_1)
        ep2 = (b.chain_index_2, b.res_id_2, b.atom_name_2)
        existing_bonds.add((min(ep1, ep2), max(ep1, ep2)))

    added_bonds: list[Bond] = []
    diagnostics: list[dict] = []

    for bond in reference.bonds:
        mapped_1 = ref_to_tgt.get(bond.chain_index_1)
        mapped_2 = ref_to_tgt.get(bond.chain_index_2)
        if mapped_1 is None or mapped_2 is None:
            continue

        tgt_idx1, off1 = mapped_1
        tgt_idx2, off2 = mapped_2
        tgt_r1 = bond.res_id_1 + off1
        tgt_r2 = bond.res_id_2 + off2

        ref_seq1 = reference.sequences[bond.chain_index_1]
        ref_seq2 = reference.sequences[bond.chain_index_2]
        tgt_seq1 = target.sequences[tgt_idx1]
        tgt_seq2 = target.sequences[tgt_idx2]

        if not (
            _valid_mapped_residue(ref_seq1, tgt_seq1, bond.res_id_1, tgt_r1)
            and _valid_mapped_residue(ref_seq2, tgt_seq2, bond.res_id_2, tgt_r2)
        ):
            continue

        ep1 = (tgt_idx1, tgt_r1, bond.atom_name_1)
        ep2 = (tgt_idx2, tgt_r2, bond.atom_name_2)
        key = (min(ep1, ep2), max(ep1, ep2))
        if key in existing_bonds:
            continue

        existing_bonds.add(key)
        added_bonds.append(
            Bond(
                chain_index_1=tgt_idx1,
                res_id_1=tgt_r1,
                atom_name_1=bond.atom_name_1,
                chain_index_2=tgt_idx2,
                res_id_2=tgt_r2,
                atom_name_2=bond.atom_name_2,
                ori_chain_id_1=tgt_seq1.ori_chain_id,
                ori_chain_id_2=tgt_seq2.ori_chain_id,
            )
        )
        diagnostics.append(
            {
                "source": "inherited",
                "ref_atom1": [
                    _chain_label(reference, bond.chain_index_1),
                    bond.res_id_1,
                    bond.atom_name_1,
                ],
                "ref_atom2": [
                    _chain_label(reference, bond.chain_index_2),
                    bond.res_id_2,
                    bond.atom_name_2,
                ],
                "mapped_atom1": [
                    _chain_label(target, tgt_idx1),
                    tgt_r1,
                    bond.atom_name_1,
                ],
                "mapped_atom2": [
                    _chain_label(target, tgt_idx2),
                    tgt_r2,
                    bond.atom_name_2,
                ],
            }
        )

    if added_bonds:
        logger.info("Inherited %d bond(s) from reference structure", len(added_bonds))

    updated = Sequences(
        name=target.name,
        sequences=target.sequences,
        bonds=tuple(target.bonds) + tuple(added_bonds),
    )
    return updated, diagnostics


def load_reference_sequences(
    path: Path,
    assembly_id: Optional[str] = None,
    keep_polymer_crosslinks: bool = False,
) -> Sequences:
    """Load reference `Sequences` (including bonds) from an mmCIF or AF3 JSON file."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".cif", ".mmcif"):
        return Sequences.from_mmcif(
            path,
            assembly_id=assembly_id,
            keep_polymer_crosslinks=keep_polymer_crosslinks,
        )
    if suffix == ".json":
        return AlpahFold3Input.from_json_file(path).to_sequences()
    raise ValueError(
        f"Unsupported reference structure format '{suffix}' ({path}); expected .cif, .mmcif, or .json"
    )
