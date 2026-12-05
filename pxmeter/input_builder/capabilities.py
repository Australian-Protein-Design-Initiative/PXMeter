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
from dataclasses import dataclass
from typing import Optional

from pxmeter.input_builder.constants import VALID_OUTPUT_TYPES
from pxmeter.input_builder.seq import Sequences

logger = logging.getLogger(__name__)

VALID_ON_UNSUPPORTED = ("fail", "warn-drop", "drop")


class UnsupportedFeatureError(ValueError):
    """Raised when an input contains features an engine cannot represent under policy='fail'."""


@dataclass(frozen=True)
class DroppedFeature:
    """Single entity or bond dropped or unsupported by a target engine."""

    engine: str
    kind: str
    chain_id: Optional[str]
    detail: str
    reason: str

    def to_dict(self) -> dict:
        return {
            "engine": self.engine,
            "kind": self.kind,
            "chain_id": self.chain_id,
            "detail": self.detail,
            "reason": self.reason,
        }


def _chain_label(sequences: Sequences, chain_index: int) -> str:
    seq = sequences.sequences[chain_index]
    return seq.ori_chain_id or f"chain_{chain_index}"


def check_unsupported(sequences: Sequences, output_type: str) -> list[DroppedFeature]:
    """Return every entity or bond in `sequences` that `output_type` drops or ignores."""
    engine = output_type.strip().lower()
    if engine not in VALID_OUTPUT_TYPES:
        raise ValueError(f"Unsupported output type: {output_type}")

    if engine in ("af3", "protenix"):
        return []

    drops: list[DroppedFeature] = []
    dropped_ligand_indices: set[int] = set()

    for idx, seq in enumerate(sequences.sequences):
        if not seq.is_polymer() and seq.ccd_codes and len(seq.ccd_codes) > 1:
            dropped_ligand_indices.add(idx)
            drops.append(
                DroppedFeature(
                    engine=engine,
                    kind="multi_ccd_ligand",
                    chain_id=seq.ori_chain_id,
                    detail="+".join(seq.ccd_codes),
                    reason=f"{engine} does not support multi-CCD ligand chains",
                )
            )

    if engine == "boltz":
        for bond in sequences.bonds:
            if (
                bond.chain_index_1 in dropped_ligand_indices
                or bond.chain_index_2 in dropped_ligand_indices
            ):
                c1 = _chain_label(sequences, bond.chain_index_1)
                c2 = _chain_label(sequences, bond.chain_index_2)
                drops.append(
                    DroppedFeature(
                        engine=engine,
                        kind="covalent_bond",
                        chain_id=f"{c1},{c2}",
                        detail=(
                            f"{c1}:{bond.res_id_1}:{bond.atom_name_1}"
                            f"--{c2}:{bond.res_id_2}:{bond.atom_name_2}"
                        ),
                        reason="bond attaches to a dropped multi-CCD ligand chain",
                    )
                )
        return drops

    # engine == "openfold3"
    if sequences.bonds:
        covalent_ligand_indices: set[int] = set()
        for bond in sequences.bonds:
            seq1 = sequences.sequences[bond.chain_index_1]
            seq2 = sequences.sequences[bond.chain_index_2]
            if seq1.is_polymer() and not seq2.is_polymer():
                covalent_ligand_indices.add(bond.chain_index_2)
            elif seq2.is_polymer() and not seq1.is_polymer():
                covalent_ligand_indices.add(bond.chain_index_1)

        for idx in sorted(covalent_ligand_indices):
            if idx in dropped_ligand_indices:
                continue
            seq = sequences.sequences[idx]
            detail = (
                "+".join(seq.ccd_codes)
                if seq.ccd_codes
                else (seq.smiles or str(seq.file_path or "ligand"))
            )
            drops.append(
                DroppedFeature(
                    engine=engine,
                    kind="covalent_ligand",
                    chain_id=seq.ori_chain_id,
                    detail=detail,
                    reason=(
                        "OpenFold3 drops covalent ligands because explicit covalent "
                        "bonds cannot be expressed"
                    ),
                )
            )

        for bond in sequences.bonds:
            c1 = _chain_label(sequences, bond.chain_index_1)
            c2 = _chain_label(sequences, bond.chain_index_2)
            drops.append(
                DroppedFeature(
                    engine=engine,
                    kind="covalent_bond",
                    chain_id=f"{c1},{c2}",
                    detail=(
                        f"{c1}:{bond.res_id_1}:{bond.atom_name_1}"
                        f"--{c2}:{bond.res_id_2}:{bond.atom_name_2}"
                    ),
                    reason="OpenFold3 JSON does not support explicit covalent bonds",
                )
            )

    return drops


def enforce_unsupported_policy(
    drops: list[DroppedFeature], policy: str, output_type: str
) -> None:
    """Apply `policy` ('fail', 'warn-drop', 'drop') to detected unsupported features."""
    if policy not in VALID_ON_UNSUPPORTED:
        raise ValueError(
            f"Invalid on_unsupported policy '{policy}'; expected one of {VALID_ON_UNSUPPORTED}"
        )
    if not drops:
        return

    if policy == "fail":
        lines = [
            f"{output_type} cannot represent {len(drops)} feature(s) in this input:"
        ]
        for d in drops:
            chain_str = f"chain {d.chain_id}" if d.chain_id else "unlabelled chain"
            lines.append(f"  - [{d.kind}] {chain_str} ({d.detail}): {d.reason}")
        raise UnsupportedFeatureError("\n".join(lines))

    log_fn = logger.warning if policy == "warn-drop" else logger.debug
    for d in drops:
        chain_str = f"chain {d.chain_id}" if d.chain_id else "unlabelled chain"
        log_fn(
            "%s dropping [%s] %s (%s): %s",
            output_type,
            d.kind,
            chain_str,
            d.detail,
            d.reason,
        )
