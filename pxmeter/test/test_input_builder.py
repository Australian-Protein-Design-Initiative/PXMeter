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

import json
import logging
import tempfile
import unittest
from pathlib import Path

from pxmeter.input_builder.gen_input import run_gen_input
from pxmeter.input_builder.seq import Sequences
from pxmeter.test.test_utils import TEST_DATA_DIR


class TestInputBuilder(unittest.TestCase):
    """Test suite for pxmeter.input_builder module."""

    def setUp(self) -> None:
        super().setUp()
        self.ref_cif = TEST_DATA_DIR / "7n0a_ref.cif"
        assert self.ref_cif.exists(), "Test CIF file 7n0a_ref.cif must exist."

    def test_sequences_from_mmcif(self):
        """Sequences.from_mmcif should load sequences and bonds from CIF."""
        seqs = Sequences.from_mmcif(self.ref_cif)
        self.assertIsInstance(seqs, Sequences)
        self.assertGreater(len(seqs.sequences), 0)

        # All sequences should report a non-negative token count
        total_tokens = seqs.get_num_tokens()
        self.assertGreater(total_tokens, 0)

    def test_run_gen_input_cif_to_af3_single_file(self):
        """run_gen_input should generate a valid AF3 JSON from a CIF file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "af3_input.json"

            run_gen_input(
                input_path=self.ref_cif,
                output_path=out_json,
                input_type="cif",
                output_type="af3",
                seeds=[0, 1],
                num_seeds=None,
                assembly_id=None,
                num_cpu=1,
            )

            self.assertTrue(out_json.exists(), "AF3 JSON output file must be created.")

            with out_json.open("r", encoding="utf-8") as f:
                data = json.load(f)

            # Basic structural checks on AF3 JSON
            self.assertIn("name", data)
            self.assertIn("modelSeeds", data)
            self.assertEqual(data["modelSeeds"], [0, 1])
            self.assertIn("sequences", data)
            self.assertGreater(len(data["sequences"]), 0)

    def test_cif_to_af3_roundtrip_sequences(self):
        """CIF -> AF3 JSON -> Sequences should preserve sequences and bonds."""
        with tempfile.TemporaryDirectory() as tmpdir:
            af3_json = Path(tmpdir) / "af3_input.json"

            # First generate AF3 JSON from CIF
            run_gen_input(
                input_path=self.ref_cif,
                output_path=af3_json,
                input_type="cif",
                output_type="af3",
                seeds=[0],
                num_seeds=None,
                assembly_id=None,
                num_cpu=1,
            )

            # Load AF3 JSON back to AlpahFold3Input, then to Sequences
            from pxmeter.input_builder.model_inputs.alphafold3 import AlpahFold3Input

            af3_input = AlpahFold3Input.from_json_file(af3_json)
            seqs_from_af3 = af3_input.to_sequences()
            seqs_from_cif = Sequences.from_mmcif(self.ref_cif)

            # Compare basic properties
            self.assertEqual(len(seqs_from_cif.sequences), len(seqs_from_af3.sequences))
            self.assertEqual(
                seqs_from_cif.get_num_tokens(), seqs_from_af3.get_num_tokens()
            )

            # Bonds should be preserved as well
            self.assertEqual(len(seqs_from_cif.bonds), len(seqs_from_af3.bonds))

    def test_alphafold3_memory_json_roundtrip(self):
        """Use real CIF to test in-memory AF3 JSON roundtrip.

        Sequences (from CIF) -> AlpahFold3Input -> JSON dict -> AlpahFold3Input
        -> Sequences, basic topology should be preserved.
        """
        from pxmeter.input_builder.model_inputs.alphafold3 import AlpahFold3Input

        seqs_from_cif = Sequences.from_mmcif(self.ref_cif)
        af3_input = AlpahFold3Input.from_sequences(seqs_from_cif, seeds=[0, 1])

        json_dict = af3_input.to_json()
        af3_reloaded = AlpahFold3Input.from_json(json_dict)
        seqs_roundtrip = af3_reloaded.to_sequences()

        self.assertEqual(len(seqs_from_cif.sequences), len(seqs_roundtrip.sequences))
        self.assertEqual(
            seqs_from_cif.get_num_tokens(), seqs_roundtrip.get_num_tokens()
        )
        self.assertEqual(len(seqs_from_cif.bonds), len(seqs_roundtrip.bonds))

    def test_protenix_memory_json_roundtrip(self):
        """Use real CIF to test in-memory Protenix JSON roundtrip.

        Sequences (from CIF) -> ProtenixInput -> JSON dict -> ProtenixInput
        -> Sequences, basic topology should be preserved.
        """
        from pxmeter.input_builder.model_inputs.protenix import ProtenixInput

        seqs_from_cif = Sequences.from_mmcif(self.ref_cif)
        px_input = ProtenixInput.from_sequences(seqs_from_cif, seeds=[0, 1])

        json_dict = px_input.to_json()
        px_reloaded = ProtenixInput.from_json(json_dict)
        seqs_roundtrip = px_reloaded.to_sequences()

        self.assertEqual(len(seqs_from_cif.sequences), len(seqs_roundtrip.sequences))
        self.assertEqual(
            seqs_from_cif.get_num_tokens(), seqs_roundtrip.get_num_tokens()
        )
        self.assertEqual(len(seqs_from_cif.bonds), len(seqs_roundtrip.bonds))

    def test_sequences_to_protenix_roundtrip(self):
        """Sequences -> ProtenixInput -> Sequences should preserve topology."""
        from pxmeter.input_builder.model_inputs.protenix import ProtenixInput

        seqs_from_cif = Sequences.from_mmcif(self.ref_cif)
        px_input = ProtenixInput.from_sequences(seqs_from_cif, seeds=[0])
        seqs_roundtrip = px_input.to_sequences()

        # Same number of chains
        self.assertEqual(len(seqs_from_cif.sequences), len(seqs_roundtrip.sequences))
        # Token count should be preserved
        self.assertEqual(
            seqs_from_cif.get_num_tokens(), seqs_roundtrip.get_num_tokens()
        )
        # Bond count should be preserved
        self.assertEqual(len(seqs_from_cif.bonds), len(seqs_roundtrip.bonds))

    def test_boltz_memory_yaml_roundtrip(self):
        """Use real CIF to test in-memory Boltz YAML roundtrip.

        Sequences (from CIF) -> BoltzInput -> YAML dict -> BoltzInput
        -> Sequences. Boltz does not support ligands with multiple CCD codes,
        so this test focuses on polymer chains being preserved.
        """
        from pxmeter.input_builder.model_inputs.boltz import BoltzInput

        seqs_from_cif = Sequences.from_mmcif(self.ref_cif)
        boltz_input = BoltzInput.from_sequences(seqs_from_cif)

        yaml_dict = boltz_input.to_yaml()
        boltz_reloaded = BoltzInput.from_yaml(yaml_dict, name=boltz_input.name)
        seqs_roundtrip = boltz_reloaded.to_sequences()

        # Boltz skips ligands with multiple CCD codes, so total chain count
        # may decrease. Polymer chains should still be preserved.
        orig_polymer_seqs = [s for s in seqs_from_cif.sequences if s.is_polymer()]
        rt_polymer_seqs = [s for s in seqs_roundtrip.sequences if s.is_polymer()]

        self.assertEqual(len(orig_polymer_seqs), len(rt_polymer_seqs))
        self.assertEqual(
            sum(s.get_num_tokens() for s in orig_polymer_seqs),
            sum(s.get_num_tokens() for s in rt_polymer_seqs),
        )

    def test_long_chain_roundtrip_cif_af3_protenix_boltz(self):
        """CIF -> AF3 -> Sequences -> Protenix -> Sequences -> Boltz -> Sequences.

        This long conversion chain should preserve basic topology information
        such as chain count, token count and bond count when projected back
        to the Sequences abstraction.
        """
        from pxmeter.input_builder.model_inputs.alphafold3 import AlpahFold3Input
        from pxmeter.input_builder.model_inputs.protenix import ProtenixInput
        from pxmeter.input_builder.model_inputs.boltz import BoltzInput

        # Start from CIF as the canonical source
        seqs_from_cif = Sequences.from_mmcif(self.ref_cif)

        with tempfile.TemporaryDirectory() as tmpdir:
            af3_json = Path(tmpdir) / "af3_input.json"

            # CIF -> AF3 JSON
            run_gen_input(
                input_path=self.ref_cif,
                output_path=af3_json,
                input_type="cif",
                output_type="af3",
                seeds=[0],
                num_seeds=None,
                assembly_id=None,
                num_cpu=1,
            )

            # AF3 JSON -> Sequences
            af3_input = AlpahFold3Input.from_json_file(af3_json)
            seqs_from_af3 = af3_input.to_sequences()

        # Sequences (from AF3) -> Protenix -> Sequences
        px_input = ProtenixInput.from_sequences(seqs_from_af3, seeds=[0])
        seqs_from_protenix = px_input.to_sequences()

        # Sequences (from Protenix) -> Boltz -> Sequences
        boltz_input = BoltzInput.from_sequences(seqs_from_protenix)
        seqs_from_boltz = boltz_input.to_sequences()

        # All representations should agree on basic topology metrics
        self.assertEqual(len(seqs_from_cif.sequences), len(seqs_from_boltz.sequences))
        self.assertEqual(
            seqs_from_cif.get_num_tokens(), seqs_from_boltz.get_num_tokens()
        )
        self.assertEqual(len(seqs_from_cif.bonds), len(seqs_from_boltz.bonds))


class TestUnsupportedPolicyAndCheck(unittest.TestCase):
    """Unsupported engine features are detected, gated, and reported."""

    def _make_glyco_af3_json(self, path: Path) -> None:
        payload = {
            "name": "glyco_test",
            "modelSeeds": [0],
            "dialect": "alphafold3",
            "version": 2,
            "sequences": [
                {"protein": {"id": "A", "sequence": "MKTANIS"}},
                {"ligand": {"id": "E", "ccdCodes": ["NAG", "NAG", "BMA"]}},
            ],
            "bondedAtomPairs": [
                [["A", 5, "ND2"], ["E", 1, "C1"]],
                [["E", 1, "O4"], ["E", 2, "C1"]],
            ],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_check_unsupported_engines(self):
        from pxmeter.input_builder.capabilities import check_unsupported
        from pxmeter.input_builder.model_inputs.alphafold3 import AlpahFold3Input

        with tempfile.TemporaryDirectory() as tmpdir:
            spec = Path(tmpdir) / "spec.json"
            self._make_glyco_af3_json(spec)
            seqs = AlpahFold3Input.from_json_file(spec).to_sequences()

        self.assertEqual(check_unsupported(seqs, "af3"), [])
        self.assertEqual(check_unsupported(seqs, "protenix"), [])

        boltz_drops = check_unsupported(seqs, "boltz")
        self.assertEqual([d.kind for d in boltz_drops], ["multi_ccd_ligand", "covalent_bond", "covalent_bond"])

        of3_drops = check_unsupported(seqs, "openfold3")
        self.assertEqual([d.kind for d in of3_drops], ["multi_ccd_ligand", "covalent_bond", "covalent_bond"])

    def test_on_unsupported_fail_and_warn_drop(self):
        from pxmeter.input_builder.capabilities import UnsupportedFeatureError
        from pxmeter.input_builder.gen_input import gen_one

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            spec = tmp / "spec.json"
            self._make_glyco_af3_json(spec)

            for engine, ext in (("boltz", "yaml"), ("openfold3", "json")):
                with self.assertRaises(UnsupportedFeatureError):
                    gen_one(
                        spec,
                        tmp / f"{engine}_fail.{ext}",
                        input_type="af3",
                        output_type=engine,
                        seeds=[0],
                        on_unsupported="fail",
                    )

            for engine, ext in (("af3", "json"), ("protenix", "json")):
                out = tmp / f"{engine}_ok.{ext}"
                gen_one(
                    spec,
                    out,
                    input_type="af3",
                    output_type=engine,
                    seeds=[0],
                    on_unsupported="fail",
                )
                self.assertTrue(out.exists())

            drop_report = tmp / "boltz_drops.json"
            boltz_out = tmp / "boltz_warn.yaml"
            with self.assertLogs("pxmeter.input_builder.capabilities", level="WARNING"):
                gen_one(
                    spec,
                    boltz_out,
                    input_type="af3",
                    output_type="boltz",
                    seeds=[0],
                    on_unsupported="warn-drop",
                    drop_report_path=drop_report,
                )
            self.assertTrue(boltz_out.exists())
            report_data = json.loads(drop_report.read_text(encoding="utf-8"))
            self.assertEqual(report_data["engine"], "boltz")
            self.assertEqual(report_data["policy"], "warn-drop")
            self.assertEqual(len(report_data["dropped"]), 3)

    def test_cli_check_input(self):
        from click.testing import CliRunner
        from pxmeter.cli import cli

        with tempfile.TemporaryDirectory() as tmpdir:
            spec = Path(tmpdir) / "spec.json"
            self._make_glyco_af3_json(spec)

            runner = CliRunner()
            ok_res = runner.invoke(
                cli, ["check-input", "-i", str(spec), "-it", "af3", "-ot", "af3,protenix", "--json"]
            )
            self.assertEqual(ok_res.exit_code, 0, ok_res.output)
            ok_json = json.loads(ok_res.output)
            self.assertTrue(ok_json["af3"]["supported"])
            self.assertTrue(ok_json["protenix"]["supported"])

            bad_res = runner.invoke(
                cli, ["check-input", "-i", str(spec), "-it", "af3", "-ot", "boltz,openfold3", "--json"]
            )
            self.assertEqual(bad_res.exit_code, 1, bad_res.output)
            bad_json = json.loads(bad_res.output)
            self.assertFalse(bad_json["boltz"]["supported"])
            self.assertFalse(bad_json["openfold3"]["supported"])


class TestBondResIdsArePositions(unittest.TestCase):
    """A bond's res_id has to be a position in the chain's sequence, not its label_seq_id.

    The two agree for a deposited structure. They do not for a cropped chain written
    without _entity_poly_seq: residues 6-180 give a 175-residue sequence whose position
    15 is label_seq_id 20, and a bond left at 20 lands five residues downstream - on an
    arginine where the N-glycosylated asparagine should be.
    """

    def test_ids_numbered_from_one_are_left_alone(self):
        from pxmeter.input_builder.seq import Sequences

        self.assertEqual(Sequences._res_id_positions([1, 2, 3, 4], 4), {})

    def test_cropped_chain_is_remapped(self):
        from pxmeter.input_builder.seq import Sequences

        self.assertEqual(
            Sequences._res_id_positions([6, 7, 8, 9, 10], 5),
            {6: 1, 7: 2, 8: 3, 9: 4, 10: 5},
        )

    def test_gaps_in_a_fully_observed_chain_are_remapped(self):
        from pxmeter.input_builder.seq import Sequences

        self.assertEqual(Sequences._res_id_positions([1, 2, 5, 6], 4), {1: 1, 2: 2, 5: 3, 6: 4})

    def test_unobserved_residues_mean_the_ids_already_index_the_entity(self):
        from pxmeter.input_builder.seq import Sequences

        # Four observed residues of a ten-residue entity: the sequence came from
        # _entity_poly_seq, which label_seq_id indexes, so renumbering would break it.
        self.assertEqual(Sequences._res_id_positions([3, 4, 7, 8], 10), {})

    def test_a_modification_in_a_cropped_chain_gets_its_position(self):
        """A modification is read as a sequence position too, so it needs the same map.

        The fixture is a chain numbered 11-15 with a phosphoserine at label_seq 13 and
        no _entity_poly_seq. Its sequence is five residues long, so the modification
        belongs at position 3; left at 13 it is outside the sequence entirely, and the
        Boltz writer indexes straight into it.
        """
        seqs = Sequences.from_mmcif(TEST_DATA_DIR / "cropped_modification.cif")
        polymer = [s for s in seqs.sequences if getattr(s, "sequence", None)]
        self.assertEqual(len(polymer), 1)
        self.assertEqual(polymer[0].sequence, "AASAA")
        self.assertEqual(polymer[0].modifications, ((3, "SEP"),))

    def test_a_deposited_structure_keeps_its_bond_res_ids(self):
        """7n0a's bonds come out exactly as before: the remap must not touch them."""
        seqs = Sequences.from_mmcif(TEST_DATA_DIR / "7n0a_ref.cif", keep_polymer_crosslinks=True)
        by_chain = {
            seq.ori_chain_id: seq
            for seq in seqs.sequences
            if getattr(seq, "sequence", None)
        }
        for bond in seqs.bonds:
            for chain_id, res_id in (
                (bond.ori_chain_id_1, bond.res_id_1),
                (bond.ori_chain_id_2, bond.res_id_2),
            ):
                seq = by_chain.get(chain_id)
                if seq is not None:
                    self.assertTrue(
                        1 <= res_id <= len(seq.sequence),
                        f"{chain_id}:{res_id} outside its {len(seq.sequence)}-residue sequence",
                    )


class TestInheritBondsFromInput(unittest.TestCase):
    """Bonds missing from a design structure are inherited from its input reference."""

    def test_inherit_bonds_with_inserted_binder_and_no_duplicates(self):
        from pxmeter.constants import PROTEIN
        from pxmeter.input_builder.bonds import inherit_bonds_from_sequences
        from pxmeter.input_builder.seq import Bond, LigandChainSequence, PolymerChainSequence

        ref = Sequences(
            name="ref",
            sequences=(
                PolymerChainSequence(sequence="MKTANIS", entity_type=PROTEIN, ori_chain_id="A"),
                LigandChainSequence(ccd_codes=("NAG", "NAG"), ori_chain_id="E"),
            ),
            bonds=(
                Bond(0, 5, "ND2", 1, 1, "C1", ori_chain_id_1="A", ori_chain_id_2="E"),
                Bond(1, 1, "O4", 1, 2, "C1", ori_chain_id_1="E", ori_chain_id_2="E"),
            ),
        )
        # Design inserts binder chain B at index 1, shifting E to index 2, and only keeps intra-glycan bond.
        design = Sequences(
            name="design",
            sequences=(
                PolymerChainSequence(sequence="MKTANIS", entity_type=PROTEIN, ori_chain_id="A"),
                PolymerChainSequence(sequence="GGGG", entity_type=PROTEIN, ori_chain_id="B"),
                LigandChainSequence(ccd_codes=("NAG", "NAG"), ori_chain_id="E"),
            ),
            bonds=(
                Bond(2, 1, "O4", 2, 2, "C1", ori_chain_id_1="E", ori_chain_id_2="E"),
            ),
        )

        merged, diags = inherit_bonds_from_sequences(design, ref)
        self.assertEqual(len(merged.bonds), 2)
        self.assertEqual(len(diags), 1)
        inherited = merged.bonds[1]
        self.assertEqual((inherited.chain_index_1, inherited.res_id_1, inherited.atom_name_1), (0, 5, "ND2"))
        self.assertEqual((inherited.chain_index_2, inherited.res_id_2, inherited.atom_name_2), (2, 1, "C1"))
        self.assertEqual(diags[0]["source"], "inherited")

    def test_inherit_bonds_across_cropped_polymer(self):
        from pxmeter.constants import PROTEIN
        from pxmeter.input_builder.bonds import inherit_bonds_from_sequences
        from pxmeter.input_builder.seq import Bond, LigandChainSequence, PolymerChainSequence

        ref_seq = "AAAAAKNYTFANISGGGGGG"  # length 20; N at 1-based index 12 (0-based 11)
        tgt_seq = ref_seq[5:18]  # cropped by 5 at N-terminus -> N moves to 1-based index 7
        ref = Sequences(
            name="ref",
            sequences=(
                PolymerChainSequence(sequence=ref_seq, entity_type=PROTEIN, ori_chain_id="A"),
                LigandChainSequence(ccd_codes=("NAG",), ori_chain_id="E"),
            ),
            bonds=(Bond(0, 12, "ND2", 1, 1, "C1", ori_chain_id_1="A", ori_chain_id_2="E"),),
        )
        design = Sequences(
            name="design",
            sequences=(
                PolymerChainSequence(sequence=tgt_seq, entity_type=PROTEIN, ori_chain_id="A"),
                LigandChainSequence(ccd_codes=("NAG",), ori_chain_id="E"),
            ),
            bonds=(),
        )

        merged, diags = inherit_bonds_from_sequences(design, ref)
        self.assertEqual(len(merged.bonds), 1)
        self.assertEqual(merged.bonds[0].res_id_1, 7)
        self.assertEqual(diags[0]["mapped_atom1"], ["A", 7, "ND2"])

    def test_identical_glycans_do_not_cross_wire(self):
        from pxmeter.constants import PROTEIN
        from pxmeter.input_builder.bonds import inherit_bonds_from_sequences
        from pxmeter.input_builder.seq import Bond, LigandChainSequence, PolymerChainSequence

        ref = Sequences(
            name="ref",
            sequences=(
                PolymerChainSequence(sequence="MKTANISKTANIS", entity_type=PROTEIN, ori_chain_id="A"),
                LigandChainSequence(ccd_codes=("NAG", "NAG"), ori_chain_id="E"),
                LigandChainSequence(ccd_codes=("NAG", "NAG"), ori_chain_id="F"),
            ),
            bonds=(
                Bond(0, 5, "ND2", 1, 1, "C1", ori_chain_id_1="A", ori_chain_id_2="E"),
                Bond(0, 10, "ND2", 2, 1, "C1", ori_chain_id_1="A", ori_chain_id_2="F"),
            ),
        )
        design = Sequences(
            name="design",
            sequences=(
                PolymerChainSequence(sequence="MKTANISKTANIS", entity_type=PROTEIN, ori_chain_id="A"),
                LigandChainSequence(ccd_codes=("NAG", "NAG"), ori_chain_id="F"),
                LigandChainSequence(ccd_codes=("NAG", "NAG"), ori_chain_id="E"),
            ),
            bonds=(),
        )

        merged, _ = inherit_bonds_from_sequences(design, ref)
        self.assertEqual(len(merged.bonds), 2)
        by_res = {b.res_id_1: merged.sequences[b.chain_index_2].ori_chain_id for b in merged.bonds}
        self.assertEqual(by_res, {5: "E", 10: "F"})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    unittest.main()


class TestEntityPolyCrossCheck(unittest.TestCase):
    """`_entity_poly_seq` is cross-checked against the observed residues."""

    def test_is_subsequence(self):
        """Gaps are fine; a different sequence is not."""
        self.assertTrue(Sequences._is_subsequence("ACDE", "ACDE"))
        self.assertTrue(Sequences._is_subsequence("ADE", "ACDE"))  # gap
        self.assertTrue(Sequences._is_subsequence("", "ACDE"))
        self.assertTrue(Sequences._is_subsequence("AXE", "ACDE"))  # unknown component
        self.assertFalse(Sequences._is_subsequence("ACDEF", "ACDE"))  # too long
        self.assertFalse(Sequences._is_subsequence("EDCA", "ACDE"))  # reordered
        self.assertFalse(Sequences._is_subsequence("GGGG", "AAAA"))  # different chain

    def test_deposited_structure_is_unchanged(self):
        """A well-formed file keeps its entity sequences and logs nothing."""
        with self.assertNoLogs("pxmeter.input_builder.seq", level="WARNING"):
            seqs = Sequences.from_mmcif(TEST_DATA_DIR / "7n0a_ref.cif")
        self.assertGreater(len(seqs.sequences), 0)

    def test_mismatched_entity_poly_falls_back_to_atom_site(self):
        """A chain whose atoms contradict its entity gets its observed sequence."""
        cif = TEST_DATA_DIR / "mismatched_entity_poly.cif"
        with self.assertLogs("pxmeter.input_builder.seq", level="WARNING") as ctx:
            seqs = Sequences.from_mmcif(cif)
        self.assertIn("Chain B is assigned to entity 1", ctx.output[0])

        by_chain = {s.ori_chain_id: s.sequence for s in seqs.sequences}
        # Chain A agrees with the entity record and is left alone.
        self.assertEqual(by_chain["A"], "AAAA")
        # Chain B is poly-GLY in atom_site despite the poly-ALA entity record.
        self.assertEqual(by_chain["B"], "GGGG")
