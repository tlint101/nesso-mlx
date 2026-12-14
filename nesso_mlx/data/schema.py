# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 nesso-mlx contributors
# Adapted from recursionpharma/nesso (Apache-2.0) for Apple MLX.
# Adapted from https://github.com/jwohlwend/boltz, MIT License, Copyright (c) 2024 Jeremy Wohlwend

"""Constants, structured data types, YAML schema validation, and batch input parsers.

Covers:
- Upstream Nesso / Boltz-2 token, atom, bond, chirality, hybridization, and chain
  lookup tables (100% index-identical to ``recursionpharma/nesso``).
- Structured NumPy ``Structure``, ``Record``, ``Manifest``, and ``Tokenized`` types
  with zero ``torch`` or ``mashumaro`` dependencies.
- Boltz-2-style YAML parsing and validation (``protein`` with optional ``esm:``,
  ``ligand`` with mutually exclusive ``smiles`` / ``ccd`` / ``sdf``, optional
  ``conformer:``, and ``properties.affinity.binder``), plus deterministic ETKDG
  and pre-generated 3D conformer injection for parity fixtures.
- First-class ``nesso-mlx screen`` parsers for raw AA / FASTA sequences and
  CSV / TSV / ``.smi`` SMILES batches.
"""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml  # type: ignore[import-untyped]
from rdkit import Chem
from rdkit.Chem import rdDistGeom

from nesso_mlx.data.ccd import (
    DEFAULT_MODEL_DIR,
    CCDStore,
    load_ccd_mol_dict,
    open_ccd,
    warn_untrusted_pickle,
)

####################################################################################################
# CONSTANTS (EXACT UPSTREAM INDEXING)
####################################################################################################

# Chains
chain_types: list[str] = [
    "PROTEIN",
    "DNA",
    "RNA",
    "NONPOLYMER",
]
chain_type_ids: dict[str, int] = {chain: i for i, chain in enumerate(chain_types)}

# Residues & Tokens
canonical_tokens: list[str] = [
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "UNK",  # unknown protein token
]

tokens: list[str] = [
    "<pad>",
    "-",
    *canonical_tokens,
    "A",
    "G",
    "C",
    "U",
    "N",  # unknown rna token
    "DA",
    "DG",
    "DC",
    "DT",
    "DN",  # unknown dna token
]

token_ids: dict[str, int] = {token: i for i, token in enumerate(tokens)}
num_tokens: int = len(tokens)
unk_token: dict[str, str] = {"PROTEIN": "UNK", "DNA": "DN", "RNA": "N"}
unk_token_ids: dict[str, int] = {m: token_ids[t] for m, t in unk_token.items()}

prot_letter_to_token: dict[str, str] = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "E": "GLU",
    "Q": "GLN",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
    "X": "UNK",
    "J": "UNK",
    "B": "UNK",
    "Z": "UNK",
    "O": "UNK",
    "U": "UNK",
    "-": "-",
}

VALID_PROTEIN_LETTERS: frozenset[str] = frozenset(
    k for k in prot_letter_to_token if k != "-"
)

# Atoms
num_elements: int = 128

chirality_types: list[str] = [
    "CHI_UNSPECIFIED",
    "CHI_TETRAHEDRAL_CW",
    "CHI_TETRAHEDRAL_CCW",
    "CHI_SQUAREPLANAR",
    "CHI_OCTAHEDRAL",
    "CHI_TRIGONALBIPYRAMIDAL",
    "CHI_OTHER",
]
chirality_type_ids: dict[str, int] = {
    chirality: i for i, chirality in enumerate(chirality_types)
}
unk_chirality_type: str = "CHI_OTHER"

hybridization_map: list[str] = [
    "S",
    "SP",
    "SP2",
    "SP2D",
    "SP3",
    "SP3D",
    "SP3D2",
    "OTHER",
    "UNSPECIFIED",
]
hybridization_type_ids: dict[str, int] = {
    hybrid: i for i, hybrid in enumerate(hybridization_map)
}
unk_hybridization_type: str = "UNSPECIFIED"

# fmt: off
ref_atoms: dict[str, list[str]] = {
    "PAD": [],
    "UNK": ["N", "CA", "C", "O", "CB"],
    "-": [],
    "ALA": ["N", "CA", "C", "O", "CB"],
    "ARG": ["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
    "ASN": ["N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"],
    "ASP": ["N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"],
    "CYS": ["N", "CA", "C", "O", "CB", "SG"],
    "GLN": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"],
    "GLU": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"],
    "GLY": ["N", "CA", "C", "O"],
    "HIS": ["N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"],
    "ILE": ["N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"],
    "LEU": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"],
    "LYS": ["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"],
    "MET": ["N", "CA", "C", "O", "CB", "CG", "SD", "CE"],
    "PHE": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "PRO": ["N", "CA", "C", "O", "CB", "CG", "CD"],
    "SER": ["N", "CA", "C", "O", "CB", "OG"],
    "THR": ["N", "CA", "C", "O", "CB", "OG1", "CG2"],
    "TRP": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "TYR": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"],
    "VAL": ["N", "CA", "C", "O", "CB", "CG1", "CG2"],
    "A": ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'", "N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"],
    "G": ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'", "N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"],
    "C": ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'", "N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"],
    "U": ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'", "N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"],
    "N": ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"],
    "DA": ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"],
    "DG": ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"],
    "DC": ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"],
    "DT": ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N1", "C2", "O2", "N3", "C4", "O4", "C5", "C7", "C6"],
    "DN": ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'"],
}

res_to_center_atom: dict[str, str] = {
    "UNK": "CA",
    "ALA": "CA",
    "ARG": "CA",
    "ASN": "CA",
    "ASP": "CA",
    "CYS": "CA",
    "GLN": "CA",
    "GLU": "CA",
    "GLY": "CA",
    "HIS": "CA",
    "ILE": "CA",
    "LEU": "CA",
    "LYS": "CA",
    "MET": "CA",
    "PHE": "CA",
    "PRO": "CA",
    "SER": "CA",
    "THR": "CA",
    "TRP": "CA",
    "TYR": "CA",
    "VAL": "CA",
    "A": "C1'",
    "G": "C1'",
    "C": "C1'",
    "U": "C1'",
    "N": "C1'",
    "DA": "C1'",
    "DG": "C1'",
    "DC": "C1'",
    "DT": "C1'",
    "DN": "C1'",
}

res_to_disto_atom: dict[str, str] = {
    "UNK": "CB",
    "ALA": "CB",
    "ARG": "CB",
    "ASN": "CB",
    "ASP": "CB",
    "CYS": "CB",
    "GLN": "CB",
    "GLU": "CB",
    "GLY": "CA",
    "HIS": "CB",
    "ILE": "CB",
    "LEU": "CB",
    "LYS": "CB",
    "MET": "CB",
    "PHE": "CB",
    "PRO": "CB",
    "SER": "CB",
    "THR": "CB",
    "TRP": "CB",
    "TYR": "CB",
    "VAL": "CB",
    "A": "C4",
    "G": "C4",
    "C": "C2",
    "U": "C2",
    "N": "C1'",
    "DA": "C4",
    "DG": "C4",
    "DC": "C2",
    "DT": "C2",
    "DN": "C1'",
}
# fmt: on

res_to_center_atom_id: dict[str, int] = {
    res: ref_atoms[res].index(atom) for res, atom in res_to_center_atom.items()
}
res_to_disto_atom_id: dict[str, int] = {
    res: ref_atoms[res].index(atom) for res, atom in res_to_disto_atom.items()
}

# Bonds
bond_types: list[str] = [
    "OTHER",
    "SINGLE",
    "DOUBLE",
    "TRIPLE",
    "AROMATIC",
    "COVALENT",
]
bond_type_ids: dict[str, int] = {bond: i for i, bond in enumerate(bond_types)}
unk_bond_type: str = "OTHER"

# Contacts
pocket_contact_info: dict[str, int] = {
    "UNSPECIFIED": 0,
    "UNSELECTED": 1,
    "POCKET": 2,
    "BINDER": 3,
}

# Chunking
chunk_size_threshold: int = 384

####################################################################################################
# STRUCTURED NUMPY DTYPES & DATACLASSES
####################################################################################################

Atom = [
    ("name", np.dtype("<U4")),
    ("coords", np.dtype("3f4")),
    ("is_present", np.dtype("?")),
    ("element", np.dtype("i1")),
    ("charge", np.dtype("f4")),
]

Bond = [
    ("chain_1", np.dtype("i4")),
    ("chain_2", np.dtype("i4")),
    ("res_1", np.dtype("i4")),
    ("res_2", np.dtype("i4")),
    ("atom_1", np.dtype("i4")),
    ("atom_2", np.dtype("i4")),
    ("type", np.dtype("i1")),
]

Residue = [
    ("name", np.dtype("<U5")),
    ("res_type", np.dtype("i1")),
    ("res_idx", np.dtype("i4")),
    ("atom_idx", np.dtype("i4")),
    ("atom_num", np.dtype("i4")),
    ("atom_center", np.dtype("i4")),
    ("atom_disto", np.dtype("i4")),
    ("is_standard", np.dtype("?")),
    ("is_present", np.dtype("?")),
]

Chain = [
    ("name", np.dtype("<U5")),
    ("mol_type", np.dtype("i1")),
    ("entity_id", np.dtype("i4")),
    ("sym_id", np.dtype("i4")),
    ("asym_id", np.dtype("i4")),
    ("atom_idx", np.dtype("i4")),
    ("atom_num", np.dtype("i4")),
    ("res_idx", np.dtype("i4")),
    ("res_num", np.dtype("i4")),
]

Connection = [
    ("chain_1", np.dtype("i4")),
    ("chain_2", np.dtype("i4")),
    ("res_1", np.dtype("i4")),
    ("res_2", np.dtype("i4")),
    ("atom_1", np.dtype("i4")),
    ("atom_2", np.dtype("i4")),
]

Interface = [
    ("chain_1", np.dtype("i4")),
    ("chain_2", np.dtype("i4")),
]

Coords = [
    ("coords", np.dtype("3f4")),
]

Ensemble = [
    ("atom_coord_idx", np.dtype("i4")),
    ("atom_num", np.dtype("i4")),
]

Token = [
    ("token_idx", np.dtype("i4")),
    ("atom_idx", np.dtype("i4")),
    ("atom_num", np.dtype("i4")),
    ("res_idx", np.dtype("i4")),
    ("res_type", np.dtype("i4")),
    ("res_name", np.dtype("<U8")),
    ("sym_id", np.dtype("i4")),
    ("asym_id", np.dtype("i4")),
    ("entity_id", np.dtype("i4")),
    ("mol_type", np.dtype("i4")),
    ("center_idx", np.dtype("i4")),
    ("disto_idx", np.dtype("i4")),
    ("center_coords", np.dtype("3f4")),
    ("disto_coords", np.dtype("3f4")),
    ("resolved_mask", np.dtype("?")),
    ("disto_mask", np.dtype("?")),
    ("modified", np.dtype("?")),
]

TokenBond = [
    ("token_1", np.dtype("i4")),
    ("token_2", np.dtype("i4")),
    ("type", np.dtype("i1")),
]


@dataclass(frozen=True)
class Structure:
    """Coarse-grained structure container matching upstream ``nesso.data.types.Structure``."""

    atoms: np.ndarray
    bonds: np.ndarray
    residues: np.ndarray
    chains: np.ndarray
    interfaces: np.ndarray
    mask: np.ndarray
    coords: np.ndarray
    ensemble: np.ndarray

    @classmethod
    def load(cls, path: Path | str) -> Structure:
        """Load a ``Structure`` from an ``.npz`` archive."""
        with np.load(path, allow_pickle=False) as loaded:
            return cls(
                atoms=loaded["atoms"],
                bonds=loaded["bonds"],
                residues=loaded["residues"],
                chains=loaded["chains"],
                interfaces=loaded["interfaces"],
                mask=loaded["mask"],
                coords=loaded["coords"],
                ensemble=loaded["ensemble"],
            )

    def dump(self, path: Path | str) -> None:
        """Save this ``Structure`` to a compressed ``.npz`` archive."""
        np.savez_compressed(str(path), **asdict(self))

    def remove_invalid_chains(self, mask: np.ndarray | None = None) -> Structure:
        """Return a compacted ``Structure`` keeping only chains where ``mask`` is True."""
        entity_counter: dict[int, int] = {}
        atom_idx, res_idx, chain_idx = 0, 0, 0
        atoms_list: list[np.ndarray] = []
        residues_list: list[Any] = []
        chains_list: list[Any] = []
        atom_map: dict[int, int] = {}
        res_map: dict[int, int] = {}
        chain_map: dict[int, int] = {}

        mask_to_use = mask if mask is not None else self.mask
        for i, chain in enumerate(self.chains):
            if not mask_to_use[i]:
                continue

            entity_id = int(chain["entity_id"])
            if entity_id not in entity_counter:
                entity_counter[entity_id] = 0
            else:
                entity_counter[entity_id] += 1

            new_chain = chain.copy()
            new_chain["atom_idx"] = atom_idx
            new_chain["res_idx"] = res_idx
            new_chain["asym_id"] = chain_idx
            new_chain["sym_id"] = entity_counter[entity_id]
            chains_list.append(new_chain)
            chain_map[i] = chain_idx
            chain_idx += 1

            res_start = int(chain["res_idx"])
            res_end = res_start + int(chain["res_num"])
            for j, res in enumerate(self.residues[res_start:res_end]):
                new_res = res.copy()
                new_res["atom_idx"] = atom_idx
                new_res["atom_center"] = (
                    atom_idx + int(new_res["atom_center"]) - int(res["atom_idx"])
                )
                new_res["atom_disto"] = (
                    atom_idx + int(new_res["atom_disto"]) - int(res["atom_idx"])
                )
                residues_list.append(new_res)
                res_map[res_start + j] = res_idx
                res_idx += 1

                start = int(res["atom_idx"])
                end = start + int(res["atom_num"])
                atoms_list.append(self.atoms[start:end])
                atom_map.update({k: atom_idx + k - start for k in range(start, end)})
                atom_idx += int(res["atom_num"])

        atoms = (
            np.concatenate(atoms_list).astype(Atom, copy=False)
            if atoms_list
            else np.array([], dtype=Atom)
        )
        residues = np.array(residues_list, dtype=Residue)
        chains = np.array(chains_list, dtype=Chain)

        bonds_list = []
        for bond in self.bonds:
            a1 = int(bond["atom_1"])
            a2 = int(bond["atom_2"])
            if a1 in atom_map and a2 in atom_map:
                new_bond = bond.copy()
                new_bond["chain_1"] = chain_map[int(bond["chain_1"])]
                new_bond["chain_2"] = chain_map[int(bond["chain_2"])]
                new_bond["res_1"] = res_map[int(bond["res_1"])]
                new_bond["res_2"] = res_map[int(bond["res_2"])]
                new_bond["atom_1"] = atom_map[a1]
                new_bond["atom_2"] = atom_map[a2]
                bonds_list.append(new_bond)
        bonds = np.array(bonds_list, dtype=Bond)

        new_interfaces = []
        for iface in self.interfaces:
            c1, c2 = int(iface["chain_1"]), int(iface["chain_2"])
            if c1 in chain_map and c2 in chain_map:
                new_interfaces.append((chain_map[c1], chain_map[c2]))
        interfaces = np.array(new_interfaces, dtype=Interface)

        new_mask = np.ones(len(chains), dtype=bool)
        coord_rows = [(x,) for x in atoms["coords"]]
        coords = np.array(coord_rows, dtype=Coords)
        ensemble = np.array([(0, len(coords))], dtype=Ensemble)

        return Structure(
            atoms=atoms,
            bonds=bonds,
            residues=residues,
            chains=chains,
            interfaces=interfaces,
            mask=new_mask,
            coords=coords,
            ensemble=ensemble,
        )


@dataclass(frozen=True)
class ChainInfo:
    """Metadata for one chain inside a :class:`Record`."""

    chain_name: str
    msa_id: str | int

    def to_dict(self) -> dict[str, Any]:
        return {"chain_name": self.chain_name, "msa_id": self.msa_id}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChainInfo:
        return cls(chain_name=str(data["chain_name"]), msa_id=data["msa_id"])


@dataclass(frozen=True)
class Record:
    """Inference record describing chains and binder chain id."""

    id: str
    chains: list[ChainInfo]
    binder_asym_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "chains": [c.to_dict() for c in self.chains],
            "binder_asym_id": self.binder_asym_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Record:
        binder = data.get("binder_asym_id")
        return cls(
            id=str(data["id"]),
            chains=[ChainInfo.from_dict(c) for c in data["chains"]],
            binder_asym_id=int(binder) if binder is not None else None,
        )

    @classmethod
    def load(cls, path: Path | str) -> Record:
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def dump(self, path: Path | str) -> None:
        with Path(path).open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f)


@dataclass(frozen=True)
class Manifest:
    """Collection of :class:`Record` objects for batch inference."""

    records: list[Record]

    def to_dict(self) -> dict[str, Any]:
        return {"records": [r.to_dict() for r in self.records]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Manifest:
        return cls(records=[Record.from_dict(r) for r in data["records"]])

    @classmethod
    def load(cls, path: Path | str) -> Manifest:
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def dump(self, path: Path | str) -> None:
        with Path(path).open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f)


@dataclass(frozen=True)
class Tokenized:
    """Tokenized representation of a :class:`Structure`."""

    tokens: np.ndarray
    bonds: np.ndarray
    structure: Structure
    record: Record | None = None


@dataclass(frozen=True)
class ParsedSchema:
    """Full in-memory result of parsing a YAML schema or direct complex."""

    structure: Structure
    record: Record
    entity_to_seq: dict[int, str]
    entity_to_esm: dict[int, str]
    ligand_mols: dict[str, Chem.Mol]


@dataclass(frozen=True)
class SmilesRecord:
    """Single ligand entry for ``nesso-mlx screen`` / ``predict_batch``."""

    id: str
    smiles: str


####################################################################################################
# INTERNAL SCHEMA ENTITIES & LIGAND CONFORMER PREPARATION
####################################################################################################


@dataclass
class _ChainData:
    mol_type: int
    entity_id: int
    residues: list[dict[str, Any]]
    ligand_mol: Chem.Mol | None = None
    ligand_res_name: str | None = None


@dataclass(frozen=True)
class _EntityProtein:
    sequence: str
    esm: str | None = None
    pocket_mask: str | None = None


@dataclass(frozen=True)
class _EntityLigandSmiles:
    smiles: str
    conformer: str | None = None


@dataclass(frozen=True)
class _EntityLigandCCD:
    ccd: str


@dataclass(frozen=True)
class _EntityLigandSDF:
    sdf: str


_Entity = _EntityProtein | _EntityLigandSmiles | _EntityLigandCCD | _EntityLigandSDF


def _resolve_relative_path(raw: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve ``raw`` against CWD first (upstream behavior), then ``base_dir``."""
    p = Path(raw)
    if p.exists() or base_dir is None or p.is_absolute():
        return p
    candidate = base_dir / p
    return candidate if candidate.exists() else p


def _load_mol(
    mol_dir: Path | None,
    code: str,
    *,
    ccd_dict: Mapping[str, Chem.Mol] | None = None,
) -> Chem.Mol:
    if ccd_dict is not None and code in ccd_dict:
        return Chem.Mol(ccd_dict[code])
    if mol_dir is None:
        msg = f"No RDKit Mol for {code!r}: not in ccd_dict and mol_dir not set"
        raise FileNotFoundError(msg)
    path = mol_dir / f"{code}.pkl"
    if not path.exists():
        msg = f"Missing component pickle: {path}"
        raise FileNotFoundError(msg)
    warn_untrusted_pickle(path, kind="component")
    with path.open("rb") as f:
        return pickle.load(f)


def get_conformer(
    mol: Chem.Mol,
    *,
    random_seed: int | None = 42,
) -> Chem.Conformer:
    """Return conformer 0 of ``mol``, generating one via ETKDGv3 if absent.

    Parameters
    ----------
    mol
        RDKit molecule (modified in-place if a conformer is embedded).
    random_seed
        Seed for deterministic ETKDGv3 embedding (default ``42``). Pass ``None``
        for RDKit's unseeded default.
    """
    if mol.GetNumConformers() == 0:
        opts: Any = rdDistGeom.ETKDGv3()
        opts.clearConfs = False
        if random_seed is not None:
            opts.randomSeed = int(random_seed)
        cid = rdDistGeom.EmbedMolecule(mol, opts)
        if cid < 0:
            opts.useRandomCoords = True
            cid = rdDistGeom.EmbedMolecule(mol, opts)
            if cid < 0:
                msg = "RDKit failed to generate a 3D conformer for ligand"
                raise ValueError(msg)
    return mol.GetConformer(0)


def _normalize_conformer_id(mol: Chem.Mol) -> None:
    """Ensure the first conformer has ID 0 (matching upstream)."""
    if mol.GetNumConformers() > 0 and mol.GetConformers()[0].GetId() != 0:
        conf = Chem.Conformer(mol.GetConformers()[0])
        conf.SetId(0)
        mol.RemoveAllConformers()
        mol.AddConformer(conf, assignId=False)


def _assign_ligand_atom_names(mol: Chem.Mol, *, force: bool = False) -> None:
    """Assign deterministic ``f"{SYM}{canonical_rank + 1}"[:4]`` atom names."""
    for atom, rnk in zip(mol.GetAtoms(), Chem.CanonicalRankAtoms(mol)):
        if not force and atom.HasProp("name"):
            continue
        sym = atom.GetSymbol().upper()
        atom.SetProp("name", f"{sym}{int(rnk) + 1}"[:4])


def _dump_ligand_mol(
    mol: Chem.Mol, mol_dir: Path | None, rid: str, *, record_id: str = ""
) -> None:
    if mol_dir is not None and rid:
        mol_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{record_id}__{rid}" if record_id else rid
        with (mol_dir / f"{stem}.pkl").open("wb") as f:
            pickle.dump(mol, f)


def prepare_ligand_mol_from_smiles(
    smiles: str,
    *,
    random_seed: int | None = 42,
) -> Chem.Mol:
    """Build a heavy-atom RDKit ``Mol`` with stereochemistry, 3D conformer, and atom names."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        msg = f"Invalid SMILES: {smiles!r}"
        raise ValueError(msg)
    mol = Chem.AddHs(mol)
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    get_conformer(mol, random_seed=random_seed)
    mol_nh = Chem.RemoveHs(mol, sanitize=False)
    _assign_ligand_atom_names(mol_nh)
    return mol_nh


def prepare_ligand_mol_from_conformer(
    conformer: Chem.Mol | Path | str | bytes,
    *,
    random_seed: int | None = 42,
    warn_pickle: bool = True,
    force_canonical_names: bool = False,
) -> Chem.Mol:
    """Load or normalize a pre-generated 3D ligand conformer.

    Accepts:
    - an in-memory ``Chem.Mol`` (copied safely),
    - RDKit binary ``bytes`` (from ``mol.ToBinary(AllProps)``),
    - a path to an ``.sdf`` / ``.mol`` file,
    - a path to a ``.pkl`` RDKit Mol pickle (emits security ``UserWarning`` when
      ``warn_pickle=True``).
    """
    if isinstance(conformer, Chem.Mol):
        mol = Chem.Mol(conformer)
    elif isinstance(conformer, (bytes, bytearray, memoryview)):
        mol = Chem.Mol(bytes(conformer))  # type: ignore[call-overload]
        if mol is None:
            msg = "Failed to deserialize RDKit Mol from binary conformer bytes"
            raise ValueError(msg)
    else:
        path = Path(conformer)
        if not path.exists():
            msg = f"Conformer file not found: {path}"
            raise FileNotFoundError(msg)
        suffix = path.suffix.lower()
        if suffix in (".sdf", ".mol"):
            mol = Chem.MolFromMolFile(str(path), removeHs=True, sanitize=True)
            if mol is None:
                msg = f"Invalid SDF/MOL conformer file: {path}"
                raise ValueError(msg)
        else:
            if warn_pickle:
                warn_untrusted_pickle(path, kind="conformer")
            with path.open("rb") as f:
                loaded = pickle.load(f)
            if not isinstance(loaded, Chem.Mol):
                msg = f"Expected RDKit Mol in {path}, got {type(loaded).__name__}"
                raise TypeError(msg)
            mol = loaded
            force_canonical_names = True

    mol = Chem.RemoveHs(mol, sanitize=False)
    _normalize_conformer_id(mol)
    get_conformer(mol, random_seed=random_seed)
    _assign_ligand_atom_names(mol, force=force_canonical_names)
    return mol


def inject_conformer_into_smiles_mol(
    smiles: str,
    conformer: Chem.Mol | Path | str | bytes,
    *,
    random_seed: int | None = 42,
    warn_pickle: bool = True,
) -> Chem.Mol:
    """Build SMILES topology & canonical names without ETKDG, injecting 3D coords from ``conformer``."""
    src = prepare_ligand_mol_from_conformer(
        conformer,
        random_seed=random_seed,
        warn_pickle=warn_pickle,
    )
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        msg = f"Invalid SMILES: {smiles!r}"
        raise ValueError(msg)
    mol = Chem.AddHs(mol)
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    mol_nh = Chem.RemoveHs(mol, sanitize=False)
    _assign_ligand_atom_names(mol_nh)

    if mol_nh.GetNumAtoms() == src.GetNumAtoms() and all(
        a1.GetAtomicNum() == a2.GetAtomicNum()
        for a1, a2 in zip(mol_nh.GetAtoms(), src.GetAtoms())
    ):
        src_conf = src.GetConformer(0)
        new_conf = Chem.Conformer(mol_nh.GetNumAtoms())
        new_conf.SetId(0)
        for idx in range(mol_nh.GetNumAtoms()):
            new_conf.SetAtomPosition(idx, src_conf.GetAtomPosition(idx))
        mol_nh.RemoveAllConformers()
        mol_nh.AddConformer(new_conf, assignId=False)
        return mol_nh
    return src


def _standard_residue(
    res_name: str,
    mol_dir: Path | None,
    res_idx: int,
    *,
    ccd_dict: Mapping[str, Chem.Mol] | None = None,
    etkdg_seed: int | None = 42,
) -> dict[str, Any]:
    name = "MET" if res_name == "MSE" else res_name
    if name not in ref_atoms or not ref_atoms[name]:
        msg = f"Unsupported or unknown residue token {name!r}"
        raise ValueError(msg)
    mol = _load_mol(mol_dir, name, ccd_dict=ccd_dict)
    mol = Chem.RemoveHs(mol, sanitize=False)
    conf = get_conformer(mol, random_seed=etkdg_seed)
    by_name = {a.GetProp("name"): a for a in mol.GetAtoms()}
    atoms: list[dict[str, Any]] = []
    for atom_name in ref_atoms[name]:
        a = by_name[atom_name]
        p = conf.GetAtomPosition(a.GetIdx())
        atoms.append(
            {
                "name": atom_name[:4],
                "element": int(a.GetAtomicNum()),
                "charge": float(a.GetFormalCharge()),
                "coord": (float(p.x), float(p.y), float(p.z)),
            }
        )
    return {
        "name": name[:5],
        "type": int(token_ids[name]),
        "idx": res_idx,
        "is_standard": True,
        "atoms": atoms,
        "bonds": [],
        "atom_center": int(res_to_center_atom_id[name]),
        "atom_disto": int(res_to_disto_atom_id[name]),
    }


def _protein_residues(
    raw_seq: str,
    mol_dir: Path | None,
    *,
    ccd_dict: Mapping[str, Chem.Mol] | None = None,
    etkdg_seed: int | None = 42,
) -> tuple[int, list[dict[str, Any]]]:
    unk = unk_token["PROTEIN"]
    mol_type = chain_type_ids["PROTEIN"]
    residues = [
        _standard_residue(
            prot_letter_to_token.get(c, unk),
            mol_dir,
            j,
            ccd_dict=ccd_dict,
            etkdg_seed=etkdg_seed,
        )
        for j, c in enumerate(raw_seq)
    ]
    return mol_type, residues


def _ligand_residue_from_mol(
    mol: Chem.Mol,
    res_name: str,
    res_idx: int,
    *,
    etkdg_seed: int | None = 42,
) -> dict[str, Any]:
    conf = get_conformer(mol, random_seed=etkdg_seed)
    idx_map: dict[int, int] = {}
    atoms: list[dict[str, Any]] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        idx_map[atom.GetIdx()] = len(atoms)
        nm = atom.GetProp("name") if atom.HasProp("name") else atom.GetSymbol().upper()
        p = conf.GetAtomPosition(atom.GetIdx())
        atoms.append(
            {
                "name": nm[:4],
                "element": int(atom.GetAtomicNum()),
                "charge": float(atom.GetFormalCharge()),
                "coord": (float(p.x), float(p.y), float(p.z)),
            }
        )
    unk_b = bond_type_ids[unk_bond_type]
    bonds: list[tuple[int, int, int]] = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i not in idx_map or j not in idx_map:
            continue
        tname = bond.GetBondType().name
        bt = bond_type_ids.get(tname, unk_b)
        bonds.append((idx_map[i], idx_map[j], int(bt)))
    unk_t = int(unk_token_ids["PROTEIN"])
    ad = min(1, len(atoms) - 1) if len(atoms) > 1 else 0
    return {
        "name": res_name[:5],
        "type": unk_t,
        "idx": res_idx,
        "is_standard": False,
        "atoms": atoms,
        "bonds": bonds,
        "atom_center": 0,
        "atom_disto": ad,
    }


def _parse_entity(kind: str, block: dict[str, Any]) -> _Entity:
    if kind == "protein":
        if "sequence" not in block:
            msg = "protein block must contain 'sequence'"
            raise ValueError(msg)
        return _EntityProtein(
            str(block["sequence"]), block.get("esm"), block.get("pocket_mask")
        )
    ligand_keys = [k for k in ("smiles", "ccd", "sdf") if k in block]
    if len(ligand_keys) != 1:
        msg = "ligand needs exactly one of 'smiles', 'ccd', or 'sdf'"
        raise ValueError(msg)
    key = ligand_keys[0]
    if key == "ccd":
        return _EntityLigandCCD(str(block["ccd"]))
    if key == "sdf":
        return _EntityLigandSDF(str(block["sdf"]))
    return _EntityLigandSmiles(str(block["smiles"]), block.get("conformer"))


def _chain_data_for_entity(
    entity: _Entity,
    mol_dir: Path | None,
    smiles_ligand_idx: list[int],
    *,
    ccd_dict: Mapping[str, Chem.Mol] | None = None,
    rid: str = "",
    record_id: str = "",
    base_dir: Path | None = None,
    injected_conformer: Chem.Mol | Path | str | bytes | None = None,
    etkdg_seed: int | None = 42,
    warn_on_custom_conformer: bool = True,
) -> _ChainData:
    if isinstance(entity, _EntityProtein):
        mol_type, residues = _protein_residues(
            entity.sequence,
            mol_dir,
            ccd_dict=ccd_dict,
            etkdg_seed=etkdg_seed,
        )
        return _ChainData(mol_type=mol_type, entity_id=-1, residues=residues)

    if isinstance(entity, _EntityLigandSmiles):
        smiles_ligand_idx[0] += 1
        res_tag = rid or "LIG"
        if injected_conformer is not None:
            mol_nh = inject_conformer_into_smiles_mol(
                entity.smiles,
                injected_conformer,
                random_seed=etkdg_seed,
                warn_pickle=warn_on_custom_conformer,
            )
        elif entity.conformer:
            conf_path = _resolve_relative_path(entity.conformer, base_dir=base_dir)
            mol_nh = prepare_ligand_mol_from_conformer(
                conf_path,
                random_seed=etkdg_seed,
                warn_pickle=warn_on_custom_conformer,
            )
        else:
            mol_nh = prepare_ligand_mol_from_smiles(
                entity.smiles, random_seed=etkdg_seed
            )
        _dump_ligand_mol(mol_nh, mol_dir, rid, record_id=record_id)
        return _ChainData(
            mol_type=chain_type_ids["NONPOLYMER"],
            entity_id=-1,
            residues=[
                _ligand_residue_from_mol(mol_nh, res_tag, 0, etkdg_seed=etkdg_seed)
            ],
            ligand_mol=mol_nh,
            ligand_res_name=res_tag[:5],
        )

    if isinstance(entity, _EntityLigandCCD):
        if injected_conformer is not None:
            mol = prepare_ligand_mol_from_conformer(
                injected_conformer,
                random_seed=etkdg_seed,
                warn_pickle=warn_on_custom_conformer,
            )
        else:
            mol = _load_mol(mol_dir, entity.ccd, ccd_dict=ccd_dict)
            mol = Chem.RemoveHs(mol, sanitize=False)
            _assign_ligand_atom_names(mol)
            get_conformer(mol, random_seed=etkdg_seed)
        _dump_ligand_mol(mol, mol_dir, rid, record_id=record_id)
        return _ChainData(
            mol_type=chain_type_ids["NONPOLYMER"],
            entity_id=-1,
            residues=[
                _ligand_residue_from_mol(mol, entity.ccd, 0, etkdg_seed=etkdg_seed)
            ],
            ligand_mol=mol,
            ligand_res_name=entity.ccd[:5],
        )

    if isinstance(entity, _EntityLigandSDF):
        res_tag = rid or "LIG"
        if injected_conformer is not None:
            mol = prepare_ligand_mol_from_conformer(
                injected_conformer,
                random_seed=etkdg_seed,
                warn_pickle=warn_on_custom_conformer,
            )
        else:
            sdf_path = _resolve_relative_path(entity.sdf, base_dir=base_dir)
            if not sdf_path.exists():
                msg = f"SDF file not found: {sdf_path}"
                raise FileNotFoundError(msg)
            mol = Chem.MolFromMolFile(str(sdf_path), removeHs=True, sanitize=True)
            if mol is None:
                msg = f"Invalid SDF: {sdf_path}"
                raise ValueError(msg)
            _assign_ligand_atom_names(mol)
            get_conformer(mol, random_seed=etkdg_seed)
        _dump_ligand_mol(mol, mol_dir, rid, record_id=record_id)
        return _ChainData(
            mol_type=chain_type_ids["NONPOLYMER"],
            entity_id=-1,
            residues=[_ligand_residue_from_mol(mol, res_tag, 0, etkdg_seed=etkdg_seed)],
            ligand_mol=mol,
            ligand_res_name=res_tag[:5],
        )

    raise TypeError(entity)


def _structure_from_chains(
    chains_map: dict[str, _ChainData], chain_order: list[str]
) -> Structure:
    atom_rows: list[tuple[Any, ...]] = []
    bond_rows: list[tuple[Any, ...]] = []
    res_rows: list[tuple[Any, ...]] = []
    coord_rows: list[tuple[Any, ...]] = []
    chain_rows: list[tuple[Any, ...]] = []
    atom_idx = 0
    res_g = 0
    sym_count: dict[int, int] = defaultdict(int)

    for asym_id, cname in enumerate(chain_order):
        ch = chains_map[cname]
        eid = ch.entity_id
        sid = sym_count[eid]
        sym_count[eid] += 1
        a0 = atom_idx
        r0 = res_g
        atom_num = sum(len(r["atoms"]) for r in ch.residues)
        res_num = len(ch.residues)
        chain_rows.append(
            (
                str(cname)[:5],
                ch.mol_type,
                eid,
                sid,
                asym_id,
                a0,
                atom_num,
                r0,
                res_num,
            )
        )
        for res in ch.residues:
            ra = atom_idx
            n_at = len(res["atoms"])
            ac = atom_idx + int(res["atom_center"])
            ad = atom_idx + int(res["atom_disto"])
            res_rows.append(
                (
                    res["name"],
                    int(res["type"]),
                    int(res["idx"]),
                    atom_idx,
                    n_at,
                    ac,
                    ad,
                    bool(res["is_standard"]),
                    True,
                )
            )
            for at in res["atoms"]:
                atom_rows.append(
                    (
                        str(at["name"])[:4],
                        (0.0, 0.0, 0.0),
                        True,
                        int(at["element"]),
                        float(at["charge"]),
                    )
                )
                coord_rows.append((at["coord"],))
                atom_idx += 1
            for b1, b2, bt in res["bonds"]:
                bond_rows.append(
                    (asym_id, asym_id, res_g, res_g, ra + b1, ra + b2, int(bt))
                )
            res_g += 1

    atoms = np.array(atom_rows, dtype=Atom)
    bonds = np.array(bond_rows, dtype=Bond) if bond_rows else np.array([], dtype=Bond)
    residues = np.array(res_rows, dtype=Residue)
    chains_arr = np.array(chain_rows, dtype=Chain)
    interfaces = np.array([], dtype=Interface)
    mask = np.ones(len(chain_rows), dtype=bool)
    coords = np.array(coord_rows, dtype=Coords)
    ensemble = np.array([(0, len(coord_rows))], dtype=Ensemble)
    return Structure(
        atoms=atoms,
        bonds=bonds,
        residues=residues,
        chains=chains_arr,
        interfaces=interfaces,
        mask=mask,
        coords=coords,
        ensemble=ensemble,
    )


def _record_from_structure(
    struct: Structure,
    entity_to_seq: dict[int, str],
    record_id: str,
    *,
    binder_asym_id: int | None = None,
) -> Record:
    prot = chain_type_ids["PROTEIN"]
    chains_rx: list[ChainInfo] = []
    for i in range(len(struct.chains)):
        if not struct.mask[i]:
            continue
        c = struct.chains[i]
        eid = int(c["entity_id"])
        mt = int(c["mol_type"])
        if mt == prot and eid in entity_to_seq:
            mid: str | int = hashlib.md5(entity_to_seq[eid].encode("utf-8")).hexdigest()
        else:
            mid = -1
        chains_rx.append(
            ChainInfo(
                chain_name=str(c["name"]).strip(),
                msa_id=mid,
            )
        )
    return Record(
        id=record_id,
        chains=chains_rx,
        binder_asym_id=binder_asym_id,
    )


####################################################################################################
# YAML VALIDATION & PARSING
####################################################################################################


def _validate_affinity_binders(
    schema: Mapping[str, Any], chain_is_ligand: Mapping[str, bool]
) -> None:
    """Validate that ``properties.affinity.binder`` references an existing ligand chain."""
    for prop in schema.get("properties") or []:
        if not isinstance(prop, dict):
            continue
        affinity = prop.get("affinity")
        if not isinstance(affinity, dict) or "binder" not in affinity:
            continue

        binder = affinity["binder"]
        if not isinstance(binder, str):
            msg = (
                "affinity.binder must be a single chain id (str), "
                f"got {type(binder).__name__}"
            )
            raise ValueError(msg)  # noqa: TRY004
        if binder not in chain_is_ligand:
            available = ", ".join(sorted(chain_is_ligand)) or "<none>"
            msg = (
                f"affinity.binder {binder!r} does not match any chain id "
                f"(available chains: {available})"
            )
            raise ValueError(msg)
        if not chain_is_ligand[binder]:
            msg = (
                f"affinity.binder {binder!r} refers to a protein chain; "
                "the binder must be a ligand chain"
            )
            raise ValueError(msg)


def _resolve_binder_asym_id(
    schema: Mapping[str, Any], chain_order: Sequence[str]
) -> int | None:
    """Return ``asym_id`` of the declared binder, or ``None`` if unspecified."""
    chain_to_asym = {cid: idx for idx, cid in enumerate(chain_order)}
    for prop in schema.get("properties") or []:
        if not isinstance(prop, dict):
            continue
        affinity = prop.get("affinity")
        if not isinstance(affinity, dict) or "binder" not in affinity:
            continue
        binder = affinity["binder"]
        if isinstance(binder, str) and binder in chain_to_asym:
            return chain_to_asym[binder]
    return None


def _chain_is_ligand_from_schema(schema: Mapping[str, Any]) -> dict[str, bool]:
    """Map chain_id -> bool indicating whether it is a ligand in ``schema``."""
    out: dict[str, bool] = {}
    for item in schema.get("sequences") or []:
        if not isinstance(item, dict) or not item:
            continue
        kind = next(iter(item)).lower()
        if kind not in ("protein", "ligand"):
            continue
        block = item[kind]
        if not isinstance(block, dict):
            continue
        raw_id = block.get("id")
        if isinstance(raw_id, str):
            ids = [raw_id]
        elif isinstance(raw_id, (list, tuple)):
            ids = [c for c in raw_id if isinstance(c, str)]
        else:
            continue
        for cid in ids:
            out[cid] = kind == "ligand"
    return out


def validate_schema(schema: Any) -> None:
    """Validate a Boltz-2-style YAML schema dict before preprocessing."""
    if not isinstance(schema, dict):
        msg = "Schema must be a mapping"
        raise ValueError(msg)  # noqa: TRY004
    _validate_affinity_binders(schema, _chain_is_ligand_from_schema(schema))


def parse_schema_full(
    schema: Any,
    mol_dir: Path | None = None,
    *,
    ccd_dict: Mapping[str, Chem.Mol] | None = None,
    record_id: str = "record",
    base_dir: Path | None = None,
    conformer_mols: Mapping[str, Chem.Mol | Path | str | bytes] | None = None,
    etkdg_seed: int | None = 42,
    warn_on_custom_conformer: bool = True,
) -> ParsedSchema:
    """Parse a Boltz-2-style YAML schema dict into a :class:`ParsedSchema`."""
    if not isinstance(schema, dict) or schema.get("version", 1) != 1:
        msg = "Schema must be a dict with version: 1"
        raise ValueError(msg)
    if "sequences" not in schema:
        msg = "Schema must contain sequences:"
        raise ValueError(msg)

    groups: dict[_Entity, list[dict[str, Any]]] = defaultdict(list)
    for item in schema["sequences"]:
        if not isinstance(item, dict) or not item:
            msg = "Each entry in sequences must be a non-empty mapping"
            raise ValueError(msg)
        kind = next(iter(item.keys())).lower()
        if kind not in ("protein", "ligand"):
            msg = f"Unsupported entity type {kind!r} (only protein, ligand)"
            raise ValueError(msg)
        block = item[kind]
        groups[_parse_entity(kind, block)].append(block)

    chains_map: dict[str, _ChainData] = {}
    chain_order: list[str] = []
    entity_to_seq: dict[int, str] = {}
    entity_to_esm: dict[int, str] = {}
    ligand_mols: dict[str, Chem.Mol] = {}
    smiles_ligand_idx = [1]

    for entity_id, (entity, blocks) in enumerate(groups.items()):
        if not isinstance(entity, _EntityProtein):
            raw_first = blocks[0]["id"]
            lid = raw_first if isinstance(raw_first, str) else next(iter(raw_first))
        else:
            lid = record_id

        injected: Chem.Mol | Path | str | bytes | None = None
        if conformer_mols is not None and not isinstance(entity, _EntityProtein):
            if lid in conformer_mols:
                injected = conformer_mols[lid]
            elif isinstance(entity, _EntityLigandCCD) and entity.ccd in conformer_mols:
                injected = conformer_mols[entity.ccd]

        data = _chain_data_for_entity(
            entity,
            mol_dir,
            smiles_ligand_idx,
            ccd_dict=ccd_dict,
            rid=lid,
            record_id=record_id,
            base_dir=base_dir,
            injected_conformer=injected,
            etkdg_seed=etkdg_seed,
            warn_on_custom_conformer=warn_on_custom_conformer,
        )
        data.entity_id = entity_id
        if isinstance(entity, _EntityProtein):
            entity_to_seq[entity_id] = entity.sequence
            if entity.esm:
                esm_resolved = _resolve_relative_path(entity.esm, base_dir=base_dir)
                entity_to_esm[entity_id] = str(esm_resolved)
        elif data.ligand_mol is not None and data.ligand_res_name is not None:
            ligand_mols.setdefault(data.ligand_res_name, data.ligand_mol)

        for block in blocks:
            raw_id = block["id"]
            for chain_id in [raw_id] if isinstance(raw_id, str) else list(raw_id):
                if chain_id not in chains_map:
                    chain_order.append(chain_id)
                chains_map[chain_id] = data

    if not chains_map:
        msg = "No chains parsed from schema"
        raise ValueError(msg)

    ligand_type = chain_type_ids["NONPOLYMER"]
    chain_is_ligand = {
        cid: cd.mol_type == ligand_type for cid, cd in chains_map.items()
    }
    _validate_affinity_binders(schema, chain_is_ligand)

    struct = _structure_from_chains(chains_map, chain_order)
    binder_asym_id = _resolve_binder_asym_id(schema, chain_order)
    rec = _record_from_structure(
        struct,
        entity_to_seq,
        record_id,
        binder_asym_id=binder_asym_id,
    )
    return ParsedSchema(
        structure=struct,
        record=rec,
        entity_to_seq=entity_to_seq,
        entity_to_esm=entity_to_esm,
        ligand_mols=ligand_mols,
    )


def parse_schema(
    schema: Any,
    mol_dir: Path | None = None,
    *,
    ccd_dict: Mapping[str, Chem.Mol] | None = None,
    record_id: str = "record",
    base_dir: Path | None = None,
    conformer_mols: Mapping[str, Chem.Mol | Path | str | bytes] | None = None,
    etkdg_seed: int | None = 42,
) -> tuple[Structure, Record, dict[int, str], dict[int, str]]:
    """Upstream-compatible ``parse_schema`` returning ``(Structure, Record, entity_to_seq, entity_to_esm)``."""
    parsed = parse_schema_full(
        schema,
        mol_dir=mol_dir,
        ccd_dict=ccd_dict,
        record_id=record_id,
        base_dir=base_dir,
        conformer_mols=conformer_mols,
        etkdg_seed=etkdg_seed,
    )
    return (
        parsed.structure,
        parsed.record,
        parsed.entity_to_seq,
        parsed.entity_to_esm,
    )


def parse_yaml_full(
    path: Path | str,
    mol_dir: Path | None = None,
    *,
    ccd_pkl: Path | str | None = None,
    ccd_dict: Mapping[str, Chem.Mol] | None = None,
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    record_id: str | None = None,
    conformer_mols: Mapping[str, Chem.Mol | Path | str | bytes] | None = None,
    etkdg_seed: int | None = 42,
) -> ParsedSchema:
    """Parse a YAML file into a :class:`ParsedSchema` (including in-memory ligand mols)."""
    yaml_path = Path(path)
    store: CCDStore | None = None
    active_ccd: Mapping[str, Chem.Mol] | None = ccd_dict
    if active_ccd is None and ccd_pkl is not None:
        p = Path(ccd_pkl)
        if p.suffix.lower() in (".sqlite", ".sqlite3", ".db"):
            store = open_ccd(p, model_dir=model_dir)
            active_ccd = store
        else:
            active_ccd = load_ccd_mol_dict(p, model_dir=model_dir)

    try:
        with yaml_path.open("r", encoding="utf-8") as f:
            schema = yaml.safe_load(f)
        rid = record_id if record_id is not None else yaml_path.stem
        return parse_schema_full(
            schema,
            mol_dir=mol_dir,
            ccd_dict=active_ccd,
            record_id=rid,
            base_dir=yaml_path.parent,
            conformer_mols=conformer_mols,
            etkdg_seed=etkdg_seed,
        )
    finally:
        if store is not None:
            store.close()


def parse_yaml(
    path: Path | str,
    mol_dir: Path | None = None,
    *,
    ccd_pkl: Path | str | None = None,
    ccd_dict: Mapping[str, Chem.Mol] | None = None,
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    record_id: str | None = None,
    conformer_mols: Mapping[str, Chem.Mol | Path | str | bytes] | None = None,
    etkdg_seed: int | None = 42,
) -> tuple[Structure, Record, dict[int, str], dict[int, str]]:
    """Upstream-compatible ``parse_yaml`` returning ``(Structure, Record, entity_to_seq, entity_to_esm)``."""
    parsed = parse_yaml_full(
        path,
        mol_dir=mol_dir,
        ccd_pkl=ccd_pkl,
        ccd_dict=ccd_dict,
        model_dir=model_dir,
        record_id=record_id,
        conformer_mols=conformer_mols,
        etkdg_seed=etkdg_seed,
    )
    return (
        parsed.structure,
        parsed.record,
        parsed.entity_to_seq,
        parsed.entity_to_esm,
    )


def build_protein_ligand_complex(
    sequence: str,
    smiles: str,
    *,
    ccd_dict: Mapping[str, Chem.Mol],
    record_id: str = "complex",
    ligand_mol: Chem.Mol | Path | str | bytes | None = None,
    esm_path: str | Path | None = None,
    etkdg_seed: int | None = 42,
) -> ParsedSchema:
    """Build a :class:`ParsedSchema` directly from ``(sequence, smiles)`` without YAML files."""
    seq = parse_protein_sequence(sequence)
    protein_block: dict[str, Any] = {"id": "A", "sequence": seq}
    if esm_path is not None:
        protein_block["esm"] = str(esm_path)

    schema: dict[str, Any] = {
        "version": 1,
        "sequences": [
            {"protein": protein_block},
            {"ligand": {"id": "B", "smiles": smiles}},
        ],
        "properties": [{"affinity": {"binder": "B"}}],
    }
    conformer_mols = {"B": ligand_mol} if ligand_mol is not None else None
    return parse_schema_full(
        schema,
        ccd_dict=ccd_dict,
        record_id=record_id,
        conformer_mols=conformer_mols,
        etkdg_seed=etkdg_seed,
    )


def discover_yaml_inputs(data: Path | str) -> list[Path]:
    """Return sorted ``.yaml`` / ``.yml`` files from a file or directory."""
    p = Path(data)
    if not p.exists():
        msg = f"Input path does not exist: {p}"
        raise FileNotFoundError(msg)
    if p.is_dir():
        yaml_paths = sorted(
            q
            for q in p.iterdir()
            if q.is_file() and q.suffix.lower() in (".yaml", ".yml")
        )
        if not yaml_paths:
            msg = f"No .yaml/.yml files found in directory: {p}"
            raise ValueError(msg)
        return yaml_paths
    if p.suffix.lower() not in (".yaml", ".yml"):
        msg = (
            f"Unable to parse filetype {p.suffix!r}; "
            "please provide a .yaml or .yml file."
        )
        raise ValueError(msg)
    return [p]


def esm_keys(entity_to_seq: Mapping[int, str]) -> dict[str, str]:
    """Return ``{md5(sequence): sequence}`` for protein entities."""
    return {
        hashlib.md5(s.encode("utf-8")).hexdigest(): s for s in entity_to_seq.values()
    }


def collect_esm_from_yamls(
    yaml_paths: Sequence[Path],
) -> tuple[dict[str, str], dict[str, str]]:
    """Scan YAML inputs for unique protein sequences and optional precomputed ``esm:`` paths.

    Returns ``(seq_by_md5, esm_paths_by_md5)``.
    """
    seq_by_msa: dict[str, str] = {}
    esm_paths: dict[str, str] = {}
    for yp in yaml_paths:
        schema = yaml.safe_load(yp.read_text(encoding="utf-8"))
        if not isinstance(schema, dict):
            continue
        for item in schema.get("sequences", []) or []:
            if not isinstance(item, dict):
                continue
            block = item.get("protein")
            if not isinstance(block, dict) or "sequence" not in block:
                continue
            seq = str(block["sequence"])
            mid = hashlib.md5(seq.encode("utf-8")).hexdigest()
            seq_by_msa.setdefault(mid, seq)
            if block.get("esm"):
                resolved = _resolve_relative_path(str(block["esm"]), base_dir=yp.parent)
                esm_paths.setdefault(mid, str(resolved))
    return seq_by_msa, esm_paths


####################################################################################################
# SCREENING INPUT PARSERS: FASTA / RAW SEQUENCE & CSV / .SMI BATCHES
####################################################################################################

_FASTA_SUFFIXES = frozenset({".fa", ".faa", ".fasta", ".fna", ".seq", ".txt"})


def _validate_protein_sequence(raw: str) -> str:
    cleaned = "".join(raw.split()).upper()
    if not cleaned:
        msg = "Protein sequence must not be empty"
        raise ValueError(msg)
    invalid = sorted({c for c in cleaned if c not in VALID_PROTEIN_LETTERS})
    if invalid:
        msg = (
            f"Protein sequence contains unsupported amino-acid characters: {invalid!r}. "
            f"Allowed letters: {''.join(sorted(VALID_PROTEIN_LETTERS))}"
        )
        raise ValueError(msg)
    return cleaned


def parse_fasta_text(text: str) -> list[tuple[str, str]]:
    """Parse FASTA-formatted text into ``[(header_id, sequence), ...]``."""
    records: list[tuple[str, str]] = []
    current_id: str | None = None
    seq_chunks: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith(">"):
            if current_id is not None:
                records.append(
                    (current_id, _validate_protein_sequence("".join(seq_chunks)))
                )
            header = line[1:].strip()
            current_id = header.split()[0] if header else f"seq_{len(records) + 1}"
            seq_chunks = []
        else:
            if current_id is None:
                # Allow plain single-sequence file without a '>' header line
                current_id = "seq_1"
            seq_chunks.append(line)

    if current_id is not None:
        records.append((current_id, _validate_protein_sequence("".join(seq_chunks))))
    return records


def parse_fasta(source: Path | str) -> list[tuple[str, str]]:
    """Parse a FASTA file path or inline FASTA text into ``[(id, sequence), ...]``."""
    if isinstance(source, Path):
        if not source.is_file():
            msg = f"FASTA file not found: {source}"
            raise FileNotFoundError(msg)
        text = source.read_text(encoding="utf-8-sig")
    else:
        s = source.strip()
        if s.startswith(">"):
            text = s
        else:
            p = Path(s)
            if not p.is_file():
                msg = f"FASTA file not found: {p}"
                raise FileNotFoundError(msg)
            text = p.read_text(encoding="utf-8-sig")
    records = parse_fasta_text(text)
    if not records:
        msg = "No protein sequences found in FASTA input"
        raise ValueError(msg)
    return records


def parse_protein_sequence(sequence_or_path: str | Path) -> str:
    """Parse a raw amino-acid sequence string, inline FASTA, or ``.fasta`` file path.

    Returns the validated uppercase single-chain amino-acid sequence.
    """
    if isinstance(sequence_or_path, Path):
        records = parse_fasta(sequence_or_path)
        if len(records) != 1:
            msg = (
                f"Expected a single protein sequence in {sequence_or_path}, "
                f"found {len(records)}"
            )
            raise ValueError(msg)
        return records[0][1]

    s = sequence_or_path.strip()
    if not s:
        msg = "Protein sequence input must not be empty"
        raise ValueError(msg)

    if s.startswith(">"):
        records = parse_fasta_text(s)
        if len(records) != 1:
            msg = f"Expected a single protein sequence in FASTA input, found {len(records)}"
            raise ValueError(msg)
        return records[0][1]

    # Check if string points to a FASTA/sequence file on disk (avoid stat on very long AA strings)
    looks_like_path = (
        len(s) <= 512
        and "\n" not in s
        and ("/" in s or "\\" in s or Path(s).suffix.lower() in _FASTA_SUFFIXES)
    )
    if looks_like_path:
        p = Path(s)
        if p.is_file():
            records = parse_fasta(p)
            if len(records) != 1:
                msg = f"Expected a single protein sequence in {p}, found {len(records)}"
                raise ValueError(msg)
            return records[0][1]
        if p.suffix.lower() in _FASTA_SUFFIXES or "/" in s or "\\" in s:
            msg = f"Protein sequence file not found: {p}"
            raise FileNotFoundError(msg)

    return _validate_protein_sequence(s)


_PDB_RESNAME_TO_AA: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "UNK": "X",
    "SEC": "U",
    "PYL": "O",
    "ASX": "B",
    "GLX": "Z",
    "XLE": "J",
    # Common modified / protonated PDB amino-acid variants
    "MSE": "M",
    "HID": "H",
    "HIE": "H",
    "HIP": "H",
    "HSD": "H",
    "HSE": "H",
    "HSP": "H",
    "CYX": "C",
    "CYM": "C",
    "ASH": "D",
    "GLH": "E",
    "SEP": "S",
    "TPO": "T",
    "PTR": "Y",
}

_PDB_NUCLEOTIDE_RESNAMES: frozenset[str] = frozenset(
    {"A", "C", "G", "U", "I", "DA", "DC", "DG", "DT", "DI", "DU"}
)


def pdb_to_seq(
    pdb_path: str | Path,
    *,
    chain: str | None = None,
    use_seqres: bool = True,
) -> str:
    """Extract a 1-letter protein amino-acid sequence from a ``.pdb`` file.

    Nesso-1 predicts binding affinity from the 1D protein sequence only (ignoring
    3D protein coordinates). This helper extracts the sequence cleanly without
    requiring Biopython:

    - Prefers ``SEQRES`` records when ``use_seqres=True`` so unresolved crystal
      loops are preserved, and automatically falls back to ``ATOM`` (plus
      modified amino-acid ``HETATM`` such as ``MSE``) records when ``SEQRES`` is
      absent (e.g. AlphaFold or stripped PDBs).
    - Stops at the first ``ENDMDL`` record so multi-model NMR PDBs are not
      duplicated.
    - Returns the sequence directly for single-chain PDBs; for multi-chain PDBs,
      pass ``chain="A"`` (or the desired chain ID).
    """
    p = Path(pdb_path).expanduser()
    if not p.is_file():
        msg = f"PDB file not found: {p}"
        raise FileNotFoundError(msg)

    seqres_chains: dict[str, list[str]] = {}
    atom_chains: dict[str, list[str]] = {}
    atom_seen: dict[str, set[str]] = {}
    in_first_model = True

    with p.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            record = line[:6].strip()
            if record == "SEQRES" and len(line) >= 20:
                cid = line[11].strip()
                resnames = line[19:].split()
                if resnames and all(r in _PDB_NUCLEOTIDE_RESNAMES for r in resnames):
                    continue
                aa_chars = [
                    _PDB_RESNAME_TO_AA[r] for r in resnames if r in _PDB_RESNAME_TO_AA
                ]
                if aa_chars:
                    seqres_chains.setdefault(cid, []).extend(aa_chars)
            elif record == "ENDMDL":
                if atom_chains:
                    in_first_model = False
            elif in_first_model and record in ("ATOM", "HETATM") and len(line) >= 27:
                resname = line[17:20].strip()
                aa = _PDB_RESNAME_TO_AA.get(resname)
                if aa is None:
                    continue
                # Keep ATOM polymer residues plus modified-AA HETATMs (e.g. MSE),
                # ignoring standalone free canonical amino-acid ligands recorded as HETATM.
                if record == "HETATM" and resname in (
                    "ALA",
                    "ARG",
                    "ASN",
                    "ASP",
                    "CYS",
                    "GLN",
                    "GLU",
                    "GLY",
                    "HIS",
                    "ILE",
                    "LEU",
                    "LYS",
                    "MET",
                    "PHE",
                    "PRO",
                    "SER",
                    "THR",
                    "TRP",
                    "TYR",
                    "VAL",
                    "UNK",
                ):
                    continue
                altloc = line[16]
                if altloc not in (" ", "A", "1"):
                    continue
                cid = line[21].strip()
                res_key = line[22:27]  # resSeq (22:26) + iCode (26)
                seen = atom_seen.setdefault(cid, set())
                if res_key not in seen:
                    seen.add(res_key)
                    atom_chains.setdefault(cid, []).append(aa)

    chains = seqres_chains if (use_seqres and seqres_chains) else atom_chains
    if not chains:
        msg = f"No protein sequence found in PDB file: {p}"
        raise ValueError(msg)

    if chain is not None:
        target_chain = chain.strip()
        if target_chain not in chains:
            available = sorted(chains)
            msg = (
                f"Chain {target_chain!r} not found in {p} "
                f"(available protein chains: {available})"
            )
            raise ValueError(msg)
        return _validate_protein_sequence("".join(chains[target_chain]))

    if len(chains) > 1:
        available = sorted(chains)
        msg = (
            f"Multiple protein chains found in {p}: {available}. "
            f"Specify which chain to extract via chain={available[0]!r}."
        )
        raise ValueError(msg)

    sole_seq = next(iter(chains.values()))
    return _validate_protein_sequence("".join(sole_seq))


def _check_unique_ids(records: Sequence[SmilesRecord]) -> None:
    seen: set[str] = set()
    duplicates: list[str] = []
    for rec in records:
        if rec.id in seen:
            duplicates.append(rec.id)
        else:
            seen.add(rec.id)
    if duplicates:
        sample = ", ".join(duplicates[:5])
        msg = f"Duplicate ligand ID(s) found in SMILES batch: {sample}"
        raise ValueError(msg)


def parse_smiles_csv(
    path: Path | str,
    *,
    smiles_column: str | None = None,
    id_column: str | None = None,
    delimiter: str = ",",
) -> list[SmilesRecord]:
    """Parse a CSV (or TSV) table with a ``smiles`` column and optional ``id`` column."""
    p = Path(path)
    if not p.is_file():
        msg = f"SMILES CSV file not found: {p}"
        raise FileNotFoundError(msg)

    with p.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if not reader.fieldnames:
            msg = f"SMILES table {p} has no header row"
            raise ValueError(msg)

        # Build case-insensitive header lookup (preserving exact DictReader keys)
        lower_to_raw = {
            name.strip().lower(): name for name in reader.fieldnames if name
        }

        if smiles_column is not None:
            if smiles_column in reader.fieldnames:
                smi_key = smiles_column
            elif smiles_column.strip().lower() in lower_to_raw:
                smi_key = lower_to_raw[smiles_column.strip().lower()]
            else:
                msg = (
                    f"Column {smiles_column!r} not found in {p} "
                    f"(available: {list(reader.fieldnames)})"
                )
                raise ValueError(msg)
        else:
            if "smiles" not in lower_to_raw:
                msg = (
                    f"Required 'smiles' column not found in {p} "
                    f"(available: {list(reader.fieldnames)})"
                )
                raise ValueError(msg)
            smi_key = lower_to_raw["smiles"]

        id_key: str | None = None
        if id_column is not None:
            if id_column in reader.fieldnames:
                id_key = id_column
            elif id_column.strip().lower() in lower_to_raw:
                id_key = lower_to_raw[id_column.strip().lower()]
            else:
                msg = (
                    f"Column {id_column!r} not found in {p} "
                    f"(available: {list(reader.fieldnames)})"
                )
                raise ValueError(msg)
        elif "id" in lower_to_raw:
            id_key = lower_to_raw["id"]

        records: list[SmilesRecord] = []
        for row_num, row in enumerate(reader, start=1):
            if not any((v or "").strip() for v in row.values()):
                continue
            smi = (row.get(smi_key) or "").strip()
            if not smi:
                msg = f"Empty SMILES value at row {row_num} in {p}"
                raise ValueError(msg)
            raw_id = (row.get(id_key) or "").strip() if id_key is not None else ""
            lig_id = raw_id or f"lig_{len(records) + 1:04d}"
            records.append(SmilesRecord(id=lig_id, smiles=smi))

    if not records:
        msg = f"No SMILES records found in {p}"
        raise ValueError(msg)
    _check_unique_ids(records)
    return records


def parse_smiles_smi(path: Path | str) -> list[SmilesRecord]:
    """Parse a whitespace-delimited ``.smi`` file (``SMILES [id]`` per line)."""
    p = Path(path)
    if not p.is_file():
        msg = f"SMILES file not found: {p}"
        raise FileNotFoundError(msg)

    records: list[SmilesRecord] = []
    for raw_line in p.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        smi = parts[0]
        lig_id = parts[1] if len(parts) > 1 else f"lig_{len(records) + 1:04d}"
        records.append(SmilesRecord(id=lig_id, smiles=smi))

    if not records:
        msg = f"No SMILES records found in {p}"
        raise ValueError(msg)
    _check_unique_ids(records)
    return records


def parse_smiles_file(
    path: Path | str,
    *,
    smiles_column: str | None = None,
    id_column: str | None = None,
) -> list[SmilesRecord]:
    """Parse a ``.csv``, ``.tsv``, or ``.smi`` ligand batch file."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".csv":
        return parse_smiles_csv(
            p, smiles_column=smiles_column, id_column=id_column, delimiter=","
        )
    if suffix == ".tsv":
        return parse_smiles_csv(
            p, smiles_column=smiles_column, id_column=id_column, delimiter="\t"
        )
    if suffix in (".smi", ".smiles", ".ism"):
        return parse_smiles_smi(p)
    msg = (
        f"Unsupported SMILES file extension {p.suffix!r} for {p}. "
        "Supported formats: .csv, .tsv, .smi, .smiles, .ism"
    )
    raise ValueError(msg)


def normalize_smiles_batch(
    items: Iterable[str | tuple[str, str] | SmilesRecord],
) -> list[SmilesRecord]:
    """Normalize an iterable of SMILES strings or ``(id, smiles)`` pairs into :class:`SmilesRecord`s."""
    records: list[SmilesRecord] = []
    for item in items:
        if isinstance(item, SmilesRecord):
            lig_id = item.id.strip() or f"lig_{len(records) + 1:04d}"
            smi = item.smiles.strip()
        elif isinstance(item, str):
            lig_id = f"lig_{len(records) + 1:04d}"
            smi = item.strip()
        elif isinstance(item, tuple) and len(item) == 2:
            raw_id, raw_smi = item
            lig_id = str(raw_id).strip() or f"lig_{len(records) + 1:04d}"
            smi = str(raw_smi).strip()
        else:
            msg = (
                "Each SMILES batch item must be a SMILES str, (id, smiles) tuple, "
                f"or SmilesRecord; got {type(item).__name__}"
            )
            raise TypeError(msg)
        if not smi:
            msg = f"Empty SMILES string for ligand {lig_id!r}"
            raise ValueError(msg)
        records.append(SmilesRecord(id=lig_id, smiles=smi))

    if not records:
        msg = "SMILES batch must contain at least one ligand"
        raise ValueError(msg)
    _check_unique_ids(records)
    return records
