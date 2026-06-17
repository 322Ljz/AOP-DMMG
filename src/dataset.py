"""FASTA parsing and PyTorch dataset objects for AOP-DMMG."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import torch
from torch.utils.data import Dataset

from .atom_feature import sequence_to_gcn_inputs

RESIDUE_TO_IDX = {
    "[PAD]": 0,
    "[CLS]": 1,
    "[SEP]": 2,
    "A": 3,
    "C": 4,
    "D": 5,
    "E": 6,
    "F": 7,
    "G": 8,
    "H": 9,
    "I": 10,
    "K": 11,
    "L": 12,
    "M": 13,
    "N": 14,
    "P": 15,
    "Q": 16,
    "R": 17,
    "S": 18,
    "T": 19,
    "V": 20,
    "W": 21,
    "Y": 22,
}

VALID_RESIDUES = set("ACDEFGHIKLMNPQRSTVWY")


@dataclass(frozen=True)
class FastaRecord:
    """One labeled FASTA record."""

    header: str
    sequence: str
    label: int


def parse_label_from_header(header: str) -> int:
    """Parse binary labels from headers containing 1/0 or positive/negative text."""
    clean_header = header.strip()
    numeric = re.search(r"(?:^|[|_\-\s])(0|1)\s*$", clean_header)
    if numeric:
        return int(numeric.group(1))

    lower = clean_header.lower()
    if "negative" in lower or re.search(r"(?:^|[|_\-\s])neg", lower):
        return 0
    if "positive" in lower or re.search(r"(?:^|[|_\-\s])pos", lower) or re.search(r"^\d+pos", lower):
        return 1
    raise ValueError(f"Cannot parse binary label from FASTA header: {header}")


def read_fasta(path: str | Path) -> List[FastaRecord]:
    """Read labeled peptide FASTA records."""
    path = Path(path)
    records: List[FastaRecord] = []
    current_header = None
    current_seq_parts: List[str] = []

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_header is not None:
                    records.append(_build_record(current_header, current_seq_parts, path))
                current_header = line[1:].strip()
                current_seq_parts = []
            else:
                current_seq_parts.append(line)

    if current_header is not None:
        records.append(_build_record(current_header, current_seq_parts, path))

    if not records:
        raise ValueError(f"No FASTA records found in {path}")
    return records


def _build_record(header: str, seq_parts: Sequence[str], path: Path) -> FastaRecord:
    sequence = "".join(seq_parts).replace(" ", "").upper()
    invalid = sorted(set(sequence) - VALID_RESIDUES)
    if invalid:
        raise ValueError(f"Unsupported residues {invalid} in {path}, header={header!r}, sequence={sequence!r}")
    return FastaRecord(header=header, sequence=sequence, label=parse_label_from_header(header))


def tokenize_sequence(sequence: str, max_len: int) -> List[int]:
    """Tokenize a peptide and pad to max_len + 1 including [CLS]."""
    tokens = [RESIDUE_TO_IDX["[CLS]"]] + [RESIDUE_TO_IDX.get(residue, RESIDUE_TO_IDX["[PAD]"]) for residue in sequence[:max_len]]
    token_max_len = max_len + 1
    tokens.extend([RESIDUE_TO_IDX["[PAD]"]] * max(token_max_len - len(tokens), 0))
    return tokens[:token_max_len]


class AOPDataset(Dataset):
    """Dataset returning sequence tokens, masks, GCN structure maps, adjacency matrices and labels."""

    def __init__(self, records: Sequence[FastaRecord], max_len: int):
        self.records = list(records)
        self.max_len = int(max_len)

        self.input_ids = []
        self.sequence_masks = []
        self.residue_masks = []
        self.structure_features = []
        self.structure_adjs = []

        for record in self.records:
            self.input_ids.append(tokenize_sequence(record.sequence, self.max_len))
            self.sequence_masks.append(build_sequence_mask(record.sequence, self.max_len))
            self.residue_masks.append(build_residue_mask(record.sequence, self.max_len))

            try:
                features, adjs = sequence_to_gcn_inputs(
                    record.sequence,
                    max_seq_len=self.max_len,
                )
                self.structure_features.append(features)
                self.structure_adjs.append(adjs)
            except Exception as exc:
                raise ValueError(
                    f"Failed to build GCN structure inputs for "
                    f"header={record.header!r}, sequence={record.sequence!r}: {exc}"
                ) from exc

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        record = self.records[idx]
        return {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "sequence_mask": torch.tensor(self.sequence_masks[idx], dtype=torch.bool),
            "residue_mask": torch.tensor(self.residue_masks[idx], dtype=torch.bool),
            "structure_features": torch.tensor(self.structure_features[idx], dtype=torch.float32),
            "structure_adjs": torch.tensor(self.structure_adjs[idx], dtype=torch.float32),
            "label": torch.tensor(record.label, dtype=torch.long),
            "header": record.header,
            "sequence": record.sequence,
            "index": idx,
        }


def load_dataset_from_fasta(path: str | Path, max_len: int) -> AOPDataset:
    """Load a FASTA file directly as an AOPDataset."""
    return AOPDataset(read_fasta(path), max_len=max_len)


def labels_from_records(records: Sequence[FastaRecord]) -> List[int]:
    """Return labels as a list for stratified splitting."""
    return [int(record.label) for record in records]


def build_sequence_mask(sequence: str, max_len: int) -> List[bool]:
    """Build a token-level mask for [CLS] + real residues; False means padding."""
    real_residue_len = min(len(sequence), max_len)
    token_max_len = max_len + 1
    mask = [True] * (real_residue_len + 1)
    mask.extend([False] * max(token_max_len - len(mask), 0))
    return mask[:token_max_len]


def build_residue_mask(sequence: str, max_len: int) -> List[bool]:
    """Build a residue-level mask for structure features; False means padding."""
    real_residue_len = min(len(sequence), max_len)
    mask = [True] * real_residue_len
    mask.extend([False] * max(max_len - len(mask), 0))
    return mask[:max_len]
