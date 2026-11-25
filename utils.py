"""Utility functions for deterministic execution, I/O, and optional text embedding extraction."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_random_seed(seed: int) -> None:
    """Configure deterministic RNG states across Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        pass


def get_device(gpu: int) -> torch.device:
    """Resolve CUDA device when available and requested, otherwise CPU."""
    if gpu is not None and gpu >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(gpu)
        return torch.device(f"cuda:{gpu}")
    return torch.device("cpu")


def write_json(path: str | Path, payload: Any) -> None:
    """Atomically serialize a JSON payload with UTF-8 encoding."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temp.replace(target)


def read_json(path: str | Path) -> Any:
    """Read a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_bert_entity_embeddings(
    dataset: str,
    bert_model_path: str,
    data_root: str | Path = "data",
    gpu: int = 0,
) -> Path:
    """Extract fixed 768-d BERT [CLS] entity embeddings from ``entity2id.txt``.

    Follows the entity text preprocessing convention of TransFIR.
    """
    from tqdm import tqdm
    from transformers import BertModel, BertTokenizer

    device = get_device(gpu)
    tokenizer = BertTokenizer.from_pretrained(bert_model_path)
    encoder = BertModel.from_pretrained(bert_model_path).to(device)
    encoder.eval()

    dataset_dir = Path(data_root) / dataset
    entity_file = dataset_dir / "entity2id.txt"
    entities: list[str] = []
    with entity_file.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            name = line.split("\t")[0]
            if dataset == "GDELT":
                name = name.split("(")[0]
            entities.append(name.strip())

    embeddings = np.zeros((len(entities), 768), dtype=np.float32)
    with torch.no_grad():
        for idx, raw_name in enumerate(tqdm(entities, desc=f"Extracting BERT embeddings ({dataset})")):
            cleaned = raw_name.replace("_", " ").replace("(", "").replace(")", "")
            inputs = tokenizer(cleaned, return_tensors="pt", add_special_tokens=True).to(device)
            outputs = encoder(**inputs)
            embeddings[idx] = outputs.last_hidden_state[0, 0].detach().cpu().numpy()

    out_path = dataset_dir / f"{dataset}_Bert_Entity_Embedding.npy"
    np.save(out_path, embeddings)
    return out_path
