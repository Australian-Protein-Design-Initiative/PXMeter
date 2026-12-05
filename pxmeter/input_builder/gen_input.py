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

import argparse
import json
import logging
import random
import re
import traceback
from pathlib import Path
from typing import Optional

from joblib import Parallel, delayed
from tqdm import tqdm

from pxmeter.input_builder.bonds import (
    inherit_bonds_from_sequences,
    load_reference_sequences,
)
from pxmeter.input_builder.capabilities import (
    VALID_ON_UNSUPPORTED,
    check_unsupported,
    enforce_unsupported_policy,
)
from pxmeter.input_builder.constants import VALID_INPUT_TYPES, VALID_OUTPUT_TYPES
from pxmeter.input_builder.interactive import run_interactive_gen
from pxmeter.input_builder.model_inputs.alphafold3 import AlpahFold3Input
from pxmeter.input_builder.model_inputs.boltz import BoltzInput
from pxmeter.input_builder.model_inputs.openfold3 import OpenFold3Input
from pxmeter.input_builder.model_inputs.protenix import ProtenixInput
from pxmeter.input_builder.seq import Sequences, SequencesFilter
from pxmeter.utils import str_to_none


def _read_raw_sequences_list(
    input_f: Path,
    input_type: str,
    assembly_id: Optional[str] = None,
    keep_polymer_crosslinks: bool = False,
) -> list[Sequences]:
    input_type = input_type.strip().lower()
    if input_type == "cif":
        return [
            Sequences.from_mmcif(
                input_f,
                assembly_id=assembly_id,
                keep_polymer_crosslinks=keep_polymer_crosslinks,
            )
        ]
    if input_type == "af3":
        return [AlpahFold3Input.from_json_file(input_f).to_sequences()]
    if input_type == "protenix":
        return [
            inp.to_sequences() for inp in ProtenixInput.from_json_file_multi(input_f)
        ]
    if input_type == "boltz":
        return [BoltzInput.from_yaml_file(input_f).to_sequences()]
    if input_type == "openfold3":
        return [
            inp.to_sequences() for inp in OpenFold3Input.from_json_file_multi(input_f)
        ]
    raise ValueError(f"Unsupported input type: {input_type}")


def _filter_sequences(
    seqs: Sequences,
    use_ori_chain_id: bool = True,
    remove_entity_types: Optional[list[str]] = None,
) -> Sequences:
    if not use_ori_chain_id:
        for seq in seqs.sequences:
            seq.ori_chain_id = None

    if remove_entity_types:
        for rm_type in remove_entity_types:
            seq_filter = SequencesFilter(seqs)
            remove_method_map = {
                "ligand": seq_filter.remove_ligand,
                "ion": seq_filter.remove_ion,
                "glycan": seq_filter.remove_glycan,
                "protein": seq_filter.remove_protein,
                "dna": seq_filter.remove_dna,
                "rna": seq_filter.remove_rna,
                "covalent_ligand": seq_filter.remove_covalent_ligand,
            }
            if rm_type in remove_method_map:
                seqs = remove_method_map[rm_type]()
            else:
                logging.warning(f"Unknown entity type to remove: {rm_type}")
    return seqs


def load_sequences_list(
    input_f: Path,
    input_type: str,
    assembly_id: Optional[str] = None,
    keep_polymer_crosslinks: bool = False,
    remove_entity_types: Optional[list[str]] = None,
    use_ori_chain_id: bool = True,
) -> list[Sequences]:
    """Load and optionally filter Sequences from a supported input file."""
    return [
        _filter_sequences(
            seqs,
            use_ori_chain_id=use_ori_chain_id,
            remove_entity_types=remove_entity_types,
        )
        for seqs in _read_raw_sequences_list(
            input_f,
            input_type,
            assembly_id=assembly_id,
            keep_polymer_crosslinks=keep_polymer_crosslinks,
        )
    ]


def gen_one(
    input_f: Path,
    output_f: Path,
    input_type: str,
    output_type: str,
    seeds: list[int],
    assembly_id: Optional[str] = None,
    keep_polymer_crosslinks: bool = False,
    remove_entity_types: Optional[list[str]] = None,
    use_ori_chain_id: bool = True,
    on_unsupported: str = "warn-drop",
    drop_report_path: Optional[Path] = None,
    bonds_from: Optional[Path] = None,
    report_path: Optional[Path] = None,
):
    """
    Generate a single model-input file from one source file.

    Args:
        input_f (Path): Input file path (CIF / AF3 JSON / Protenix JSON).
        output_f (Path): Output file path to write the converted input.
        input_type (str): Input type, e.g. "cif", "af3", or "protenix".
        output_type (str): Output type, e.g. "af3" or "protenix".
        seeds (list[int]): List of model seeds to encode in the output.
            Required for AF3, optional or unused for other formats.
        assembly_id (str | None, optional): Assembly ID for CIF input. Defaults to None.
        keep_polymer_crosslinks (bool, optional): If True, keep polymer-polymer
            crosslinks (e.g. disulfide bonds, cyclic-peptides) in the bonds list. Defaults to False.
        remove_entity_types (list[str] | None, optional): List of entity types to remove.
            Choices: "ligand", "ion", "glycan", "protein", "dna", "rna", "covalent_ligand".
        use_ori_chain_id (bool, optional): If True, use original chain ID from the input file.
            Defaults to True.
        on_unsupported (str, optional): Policy for features unsupported by `output_type`.
            Choices: "fail", "warn-drop", "drop". Defaults to "warn-drop".
        drop_report_path (Path | None, optional): Optional path to write a JSON drop report.
        bonds_from (Path | None, optional): Reference mmCIF/AF3 JSON to inherit declared bonds from.
        report_path (Path | None, optional): Optional JSON path to write bond diagnostics.
    """
    output_f.parent.mkdir(parents=True, exist_ok=True)
    seqs_list = _read_raw_sequences_list(
        input_f,
        input_type,
        assembly_id=assembly_id,
        keep_polymer_crosslinks=keep_polymer_crosslinks,
    )
    ref_seqs = (
        load_reference_sequences(
            bonds_from,
            assembly_id=assembly_id,
            keep_polymer_crosslinks=keep_polymer_crosslinks,
        )
        if bonds_from is not None
        else None
    )

    for i, seqs in enumerate(seqs_list):
        bond_diags: list[dict] = []
        if ref_seqs is not None:
            seqs, bond_diags = inherit_bonds_from_sequences(seqs, ref_seqs)

        seqs = _filter_sequences(
            seqs,
            use_ori_chain_id=use_ori_chain_id,
            remove_entity_types=remove_entity_types,
        )

        drops = check_unsupported(seqs, output_type)
        enforce_unsupported_policy(drops, on_unsupported, output_type)

        if len(seqs_list) > 1:
            name_suffix = seqs.name if seqs.name else f"query_{i}"
            name_suffix = re.sub(r"[^a-zA-Z0-9_\-]", "_", name_suffix)
            curr_output_f = output_f.with_name(
                f"{output_f.stem}_{name_suffix}{output_f.suffix}"
            )
            curr_drop_report_f = (
                drop_report_path.with_name(
                    f"{drop_report_path.stem}_{name_suffix}{drop_report_path.suffix}"
                )
                if drop_report_path is not None
                else None
            )
            curr_report_f = (
                report_path.with_name(
                    f"{report_path.stem}_{name_suffix}{report_path.suffix}"
                )
                if report_path is not None
                else None
            )
        else:
            curr_output_f = output_f
            curr_drop_report_f = drop_report_path
            curr_report_f = report_path

        if curr_drop_report_f is not None:
            curr_drop_report_f.parent.mkdir(parents=True, exist_ok=True)
            with curr_drop_report_f.open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "engine": output_type.strip().lower(),
                        "policy": on_unsupported,
                        "dropped": [d.to_dict() for d in drops],
                    },
                    f,
                    indent=2,
                )

        if curr_report_f is not None:
            curr_report_f.parent.mkdir(parents=True, exist_ok=True)
            with curr_report_f.open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "bonds_from": str(bonds_from) if bonds_from is not None else None,
                        "inherited_bonds": bond_diags,
                    },
                    f,
                    indent=2,
                )

        if output_type == "af3":
            AlpahFold3Input.from_sequences(seqs, seeds).to_json_file(curr_output_f)
        elif output_type == "protenix":
            ProtenixInput.from_sequences(seqs, seeds).to_json_file(curr_output_f)
        elif output_type == "boltz":
            BoltzInput.from_sequences(seqs).to_yaml_file(curr_output_f)
        elif output_type == "openfold3":
            OpenFold3Input.from_sequences(seqs).to_json_file(curr_output_f)
        else:
            raise ValueError(f"Unsupported output type: {output_type}")


def gen_batch(
    input_and_output_files: list[tuple[Path, Path]],
    input_type: str,
    output_type: str,
    seeds: list[int],
    assembly_id: Optional[str] = None,
    num_cpu: int = -1,
    keep_polymer_crosslinks: bool = False,
    remove_entity_types: Optional[list[str]] = None,
    use_ori_chain_id: bool = True,
    on_unsupported: str = "warn-drop",
    drop_report_path: Optional[Path] = None,
    bonds_from: Optional[Path] = None,
    report_path: Optional[Path] = None,
):
    """
    Generate model-input files for a batch of inputs in parallel.

    Args:
        input_files (list[Path]): List of input file paths.
        output_files (list[Path]): List of output file paths, same length as input_files.
        input_type (str): Input type for all files ("cif", "af3", or "protenix").
        output_type (str): Output type for all files ("af3" or "protenix").
        seeds (list[int]): List of model seeds to encode in each output.
            Required for AF3, optional or unused for other formats.
        assembly_id (str | None, optional): Assembly ID for CIF input. Defaults to None.
        num_cpu (int, optional): Number of worker processes for parallelism.
            Defaults to -1 (all available cores).
        keep_polymer_crosslinks (bool, optional): If True, keep polymer-polymer
            crosslinks (e.g. disulfide bonds, cyclic-peptides) in the bonds list. Defaults to False.
        remove_entity_types (list[str] | None, optional): List of entity types to remove.
        use_ori_chain_id (bool, optional): If True, use original chain ID from the input file.
            Defaults to True.
        on_unsupported (str, optional): Policy for features unsupported by `output_type`.
            Defaults to "warn-drop".
        drop_report_path (Path | None, optional): Optional directory for per-file JSON drop reports.
        bonds_from (Path | None, optional): Reference mmCIF/AF3 JSON to inherit declared bonds from.
        report_path (Path | None, optional): Optional directory for per-file JSON bond reports.
    """

    def try_gen_one(
        inp,
        out,
        input_type,
        output_type,
        seeds,
        assembly_id,
        keep_polymer_crosslinks,
        remove_entity_types,
        use_ori_chain_id,
        on_unsupported,
        per_file_drop_report,
        bonds_from,
        per_file_report,
    ):
        try:
            gen_one(
                inp,
                out,
                input_type,
                output_type,
                seeds,
                assembly_id,
                keep_polymer_crosslinks,
                remove_entity_types,
                use_ori_chain_id,
                on_unsupported=on_unsupported,
                drop_report_path=per_file_drop_report,
                bonds_from=bonds_from,
                report_path=per_file_report,
            )
            return 1
        except Exception as e:
            logging.error(
                "Failed to generate %s from %s: %s\n%s",
                out,
                inp,
                e,
                traceback.format_exc(),
            )
            return 0

    if input_type == "cif":
        # Shuffle CIFs to reduce the chance of memory spikes from many large files in a row
        random.shuffle(input_and_output_files)

    results = [
        r
        for r in tqdm(
            Parallel(n_jobs=num_cpu, return_as="generator_unordered")(
                delayed(try_gen_one)(
                    inp,
                    out,
                    input_type,
                    output_type,
                    seeds,
                    assembly_id,
                    keep_polymer_crosslinks,
                    remove_entity_types,
                    use_ori_chain_id,
                    on_unsupported,
                    (drop_report_path / f"{out.stem}.drop_report.json")
                    if drop_report_path is not None
                    else None,
                    bonds_from,
                    (report_path / f"{out.stem}.report.json")
                    if report_path is not None
                    else None,
                )
                for inp, out in input_and_output_files
            ),
            total=len(input_and_output_files),
            desc="Generating model inputs",
        )
    ]

    success_count = sum(results)
    total = len(results)

    success_rate = int(success_count * 10000 / total) / 100
    logging.info(
        "Success: %d, total: %d, success rate: %.2f%%",
        success_count,
        total,
        success_rate,
    )


def run_gen_input(
    input_path: Path,
    output_path: Path,
    input_type: str,
    output_type: str,
    seeds: list[int] = None,
    num_seeds: int = None,
    assembly_id: Optional[str] = None,
    num_cpu: int = -1,
    pdb_ids: Optional[str] = None,
    keep_polymer_crosslinks: bool = False,
    remove_entity_types: Optional[list[str]] = None,
    use_ori_chain_id: bool = True,
    on_unsupported: str = "warn-drop",
    drop_report_path: Optional[Path] = None,
    bonds_from: Optional[Path] = None,
    report_path: Optional[Path] = None,
):
    """
    Entry point for generating model inputs from files or directories.

    This function handles single-file and directory modes, infers suffixes
    from input/output types, and dispatches to single-file or batched
    generation.

    Args:
        input_path (Path): Input file or directory path.
        output_path (Path): Output file or directory path.
        input_type (str): Input type ("cif", "af3", or "protenix").
        output_type (str): Output type ("af3" or "protenix").
        seeds (list[int], optional): Explicit list of seeds. For AF3 output,
            exactly one of `seeds` or `num_seeds` must be provided.
        num_seeds (int, optional): Number of seeds to generate as 0..num_seeds-1.
            Required for AF3 if `seeds` is not provided.
        assembly_id (str | None, optional): Assembly ID for CIF input. Defaults to None.
        num_cpu (int, optional): Number of CPUs for parallel batch generation.
            Defaults to -1 (all available cores).
        pdb_ids (str | None, optional): Optional list of PDB IDs.
            It supports either a comma-separated string (e.g.``"7n0a,7rss"``)
            or a path to a text file containing one PDB ID per line.
            After parsing, the PDB IDs are passed here as a list of
            strings and are used to restrict which input/output files are
            generated when ``input_path`` is a directory.
        keep_polymer_crosslinks (bool, optional): If True, keep polymer-polymer
            crosslinks (e.g. disulfide bonds, cyclic-peptides) in the bonds list. Defaults to False.
        remove_entity_types (list[str] | None, optional): List of entity types to remove.
        use_ori_chain_id (bool, optional): If True, use original chain ID from the input file.
            Defaults to True.
    """
    pdb_ids_lst = []
    if pdb_ids:
        pdb_ids_path = Path(pdb_ids)
        if pdb_ids_path.is_file():
            with pdb_ids_path.open("r", encoding="utf-8") as f:
                pdb_ids_lst = [line.strip() for line in f if line.strip()]
        else:
            pdb_ids_lst = [x.strip() for x in pdb_ids.split(",") if x.strip()]

    input_type = input_type.strip().lower()
    output_type = output_type.strip().lower()

    input_is_dir = input_path.is_dir()
    if output_path.exists():
        output_is_dir = output_path.is_dir()
    else:
        output_is_dir = input_is_dir if output_path.suffix == "" else False

    assert input_type in VALID_INPUT_TYPES, f"Unsupported input type: {input_type}"
    assert output_type in VALID_OUTPUT_TYPES, f"Unsupported output type: {output_type}"

    if input_type == output_type:
        logging.warning("Input type and output type are the same")

    assert (input_is_dir and output_is_dir) or (
        not input_is_dir and not output_is_dir
    ), "Input and output should be both directories or both files."

    if output_type == "af3":
        assert (seeds is None) != (
            num_seeds is None
        ), "Either seeds or num_seeds should be provided."

    if seeds is None:
        if num_seeds is None:
            seeds = []
        else:
            seeds = list(range(num_seeds))

    if input_is_dir:
        # Select file suffixes
        if input_type == "cif":
            input_suffixes = ".cif"
        elif input_type in ["af3", "protenix", "openfold3"]:
            # protenix / af3 / openfold3
            input_suffixes = ".json"
        elif input_type == "boltz":
            input_suffixes = ".yaml"
        else:
            raise ValueError(f"Unsupported input type: {input_type}")

        if output_type in ["af3", "protenix", "openfold3"]:
            output_suffixes = ".json"
        elif output_type == "boltz":
            output_suffixes = ".yaml"
        else:
            raise ValueError(f"Unsupported output type: {output_type}")

        if pdb_ids_lst:
            input_and_output_files = [
                (
                    input_path / f"{pdb_id}{input_suffixes}",
                    output_path / f"{pdb_id}{output_suffixes}",
                )
                for pdb_id in pdb_ids_lst
            ]
        else:
            input_and_output_files = []
            for input_f in input_path.iterdir():
                if input_f.is_file() and (input_f.suffix == input_suffixes):
                    input_and_output_files.append(
                        (
                            input_f,
                            output_path / input_f.with_suffix(output_suffixes).name,
                        )
                    )

        if len(input_and_output_files) == 0:
            raise RuntimeError(
                f"No input files with suffixes {input_suffixes} found under "
                f"directory: {input_path}"
            )
        gen_batch(
            input_and_output_files,
            input_type,
            output_type,
            seeds,
            assembly_id,
            num_cpu,
            keep_polymer_crosslinks,
            remove_entity_types,
            use_ori_chain_id,
            on_unsupported=on_unsupported,
            drop_report_path=drop_report_path,
            bonds_from=bonds_from,
            report_path=report_path,
        )

    else:
        gen_one(
            input_path,
            output_path,
            input_type,
            output_type,
            seeds,
            assembly_id,
            keep_polymer_crosslinks,
            remove_entity_types,
            use_ori_chain_id,
            on_unsupported=on_unsupported,
            drop_report_path=drop_report_path,
            bonds_from=bonds_from,
            report_path=report_path,
        )
        logging.info("Generated %s from %s", output_path, input_path)


def main():
    parser = argparse.ArgumentParser(description="Generate model inputs")
    parser.add_argument(
        "-i", "--input", type=Path, required=False, help="Input file or directory"
    )
    parser.add_argument(
        "-o", "--output", type=Path, required=False, help="Output file or directory"
    )
    parser.add_argument(
        "-it",
        "--input-type",
        dest="input_type",
        type=str,
        required=False,
        help="Input type, choices: " + ", ".join(VALID_INPUT_TYPES),
        choices=VALID_INPUT_TYPES,
    )
    parser.add_argument(
        "-ot",
        "--output-type",
        dest="output_type",
        type=str,
        required=False,
        help="Output type, choices: " + ", ".join(VALID_OUTPUT_TYPES),
        choices=VALID_OUTPUT_TYPES,
    )
    parser.add_argument(
        "-I",
        "--interactive",
        action="store_true",
        help="Run in interactive mode to create an input file.",
    )
    parser.add_argument(
        "-s",
        "--seeds",
        type=str_to_none,
        default=None,
        help=(
            "Comma-separated seeds, e.g. '0,1,2'; required if --num-seeds "
            "is not provided and -ot is 'af3'."
        ),
    )
    parser.add_argument(
        "-ns",
        "--num-seeds",
        type=int,
        default=None,
        help=(
            "Number of seeds; required if --seeds is not provided " "and -ot is 'af3'."
        ),
    )
    parser.add_argument(
        "-a",
        "--assembly-id",
        dest="assembly_id",
        type=str_to_none,
        default=None,
        help=(
            "Assembly ID in the input CIF file. Defaults to None. "
            "Ignored for non-CIF input types."
        ),
    )
    parser.add_argument("-n", "--num-cpu", type=int, default=-1, help="Number of CPUs")
    parser.add_argument(
        "-p",
        "--pdb-ids",
        dest="pdb_ids",
        type=str_to_none,
        default=None,
        help=(
            "PDB IDs as a comma-separated string (e.g. '7n0a,7rss') "
            "or a path to a text file containing one PDB ID per line. "
            "This option is only applicable when the input is a directory. "
            "If not provided, all files in the input directory will be "
            "processed."
        ),
    )
    parser.add_argument(
        "--keep_polymer_crosslinks",
        action="store_true",
        help="Keep polymer-polymer crosslinks (e.g. disulfide bonds, cyclic-peptides) in the bonds list.",
    )
    parser.add_argument(
        "-rm",
        "--remove-entity-types",
        dest="remove_entity_types",
        type=str,
        default=None,
        help=(
            "Comma-separated list of entity types to remove from the input. "
            "Choices: ligand, ion, glycan, protein, dna, rna, covalent_ligand."
        ),
    )
    parser.add_argument(
        "--reassign-chain-id",
        dest="use_ori_chain_id",
        action="store_false",
        help="Reassign chain IDs, ignoring original ones from the input file.",
    )
    parser.add_argument(
        "--on-unsupported",
        dest="on_unsupported",
        type=str,
        default="warn-drop",
        choices=VALID_ON_UNSUPPORTED,
        help="Policy for features unsupported by the target engine.",
    )
    parser.add_argument(
        "--drop-report",
        dest="drop_report_path",
        type=Path,
        default=None,
        help="Optional path to write a JSON report of dropped features.",
    )
    parser.add_argument(
        "--bonds-from",
        dest="bonds_from",
        type=Path,
        default=None,
        help="Optional reference mmCIF/AF3 JSON to inherit declared bonds from.",
    )
    parser.add_argument(
        "--report",
        dest="report_path",
        type=Path,
        default=None,
        help="Optional JSON path (or directory in batch mode) to record bond diagnostics.",
    )
    parser.set_defaults(use_ori_chain_id=True)
    args = parser.parse_args()

    if args.interactive:
        run_interactive_gen()
        exit(0)

    if not all([args.input, args.output, args.input_type, args.output_type]):
        parser.error(
            "The following arguments are required when not in interactive "
            "mode: -i, -o, -it, -ot"
        )

    if args.seeds is not None:
        seeds_lst = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    else:
        seeds_lst = args.seeds

    remove_entity_types = None
    if args.remove_entity_types:
        remove_entity_types = [
            x.strip().lower() for x in args.remove_entity_types.split(",") if x.strip()
        ]

    run_gen_input(
        input_path=args.input,
        output_path=args.output,
        input_type=args.input_type,
        output_type=args.output_type,
        seeds=seeds_lst,
        num_seeds=args.num_seeds,
        assembly_id=args.assembly_id,
        num_cpu=args.num_cpu,
        pdb_ids=args.pdb_ids,
        keep_polymer_crosslinks=args.keep_polymer_crosslinks,
        remove_entity_types=remove_entity_types,
        use_ori_chain_id=args.use_ori_chain_id,
        on_unsupported=args.on_unsupported,
        drop_report_path=args.drop_report_path,
        bonds_from=args.bonds_from,
        report_path=args.report_path,
    )


if __name__ == "__main__":
    main()
