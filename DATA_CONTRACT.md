# Data contract: molecular evaluation

- Raw sources: public DeepChem MoleculeNet distribution; exact hashes in the Supporting Information and original package.
- Parse SMILES with RDKit. Canonicalize non-isomeric SMILES, group duplicates, mask contradictory labels per endpoint, discard structures without observed labels. Keep multi-fragment SMILES; no salt stripping or largest-fragment rule. Conflicts within groups with distinct isomeric SMILES are not evidence of stereochemical causation. See curation.csv for counts.
- Fingerprints: binary Morgan radius six, 1024 bits; sensitivity radii two/three at 1024 and radius six at 2048.
- Primary grouping: connected components of edges for identical Bemis--Murcko scaffold (including empty scaffold) or Tanimoto >= 0.60, using original fingerprints. GroupKFold(5); test fold f, validation (f+1) mod 5, other three training.
- Alternative Tox21 split: ignore equality of empty scaffolds only; retain nonempty equality and all original-fingerprint similarity edges. No label use in grouping. Keep primary results.
- Eligibility: both classes in training and evaluation endpoint; mask missing labels; macro average eligible endpoints then folds. Seed sensitivity: average five seeds within fold, report fold SD and mean within-fold seed SD separately.
- Similarity strata: maximum original-fingerprint similarity to a labeled training molecule for the endpoint, bins [0,.2), [.2,.4), [.4,.6]; no calibrated applicability domain claim.
- Model configurations, seeds, checkpoint criteria, dependency versions, raw data access and evidence redistribution restrictions in the source README and Supporting Information.
