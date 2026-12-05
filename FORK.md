# About this fork

This is the Australian Protein Design Initiative's fork of
[bytedance/PXMeter](https://github.com/bytedance/PXMeter).

It exists to make `pxm gen-input` usable as the folding-spec layer of
[nf-binder-design](https://github.com/Australian-Protein-Design-Initiative/nf-binder-design):
one spec per design complex, converted to each prediction engine's native input. See
`plans/folding-spec-tool.md` in that repository for the reasoning and the spike results that
led here.

## Conventions

- `upstream` is `bytedance/PXMeter`; `origin` is this fork.
- `main` is the integration branch. Everything we add lands here.
- Every distinct change gets its own branch off `main`'s upstream base, small enough to
  offer to upstream as a pull request on its own, and is then merged into `main` with
  `--no-ff`. Keeping them separable is the point: this fork is a staging area, not a
  divergence we intend to maintain forever.

## What is here that upstream does not have

| Branch | Change |
|---|---|
| `feat/pyproject-and-optional-antibody-deps` | `pyproject.toml` replaces `setup.py`; `anarcii` (and so PyTorch) moves to an optional `antibody` extra, so `uvx --from git+<url> pxm` works without a multi-GB download |
| `feat/validate-entity-poly-against-atom-site` | Chain sequences are cross-checked against the observed residues, so a file with a wrong entity-to-chain mapping no longer yields a silently wrong sequence |
| `feat/on-unsupported-and-visible-drops` | Promote silent Boltz/OpenFold3 `logger.debug` drops to warnings, add `--on-unsupported fail\|warn-drop\|drop` and `--drop-report`, and add `pxm check-input` |
| `feat/inherit-bonds-from-input` | Add `--bonds-from` and `--report` to inherit missing covalent bonds from a reference structure across crops and inserted chains |
| `fix/bond-res-ids-follow-rebuilt-sequence` | A bond's `res_id` is a position in the chain's emitted sequence, not its `label_seq_id`, for a chain written without `_entity_poly_seq` and not numbered from 1 |
| `fix/modification-positions-follow-rebuilt-sequence` | The same correction for modification positions, which are read as sequence positions by every writer |

## Planned

- Adapters for RF3, ESMFold2 and AF2, which no converter currently covers.
- Bond and link handling for structures that declare their connectivity incompletely:
  carrying topology from an input structure, geometric inference as a reported fallback,
  and repair.
- Multi-CCD entities for the engines that can take them, and visible warnings rather than
  `logger.debug` where an engine cannot.
- Precomputed MSA and template plumbing, per engine.

## Running the tests

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/python -m unittest discover -s pxmeter/test -t .
```
