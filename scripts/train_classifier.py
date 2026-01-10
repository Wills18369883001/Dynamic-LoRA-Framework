import json
import os
from pathlib import Path
from typing import Iterable, Tuple

try:
    import fasttext  # type: ignore
except Exception as e:  # pragma: no cover - import error is surfaced at runtime
    fasttext = None  # type: ignore


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
OUT_DIR = PROJECT_ROOT / "out" / "classifier"


def iter_domain_samples() -> Iterable[Tuple[str, str]]:
    """Yield (label, text) pairs from existing LoRA training jsonl files."""
    mapping = {
        "medical": ["lora_medical.jsonl", "lora_medical_mixed.jsonl"],
        "law": ["lora_law.jsonl", "lora_law_mixed.jsonl"],
    }

    for label, files in mapping.items():
        for fname in files:
            path = DATASET_DIR / fname
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    conv = obj.get("conversations") or []
                    # 简单策略：拼接所有轮次文本
                    texts = []
                    for turn in conv:
                        content = turn.get("value") or turn.get("content") or ""
                        content = str(content).strip()
                        if content:
                            texts.append(content)
                    if not texts:
                        continue
                    yield label, " ".join(texts)


def build_training_file(path: Path, max_samples_per_label: int = 50000) -> None:
    counts = {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out_f:
        for label, text in iter_domain_samples():
            c = counts.get(label, 0)
            if c >= max_samples_per_label:
                continue
            counts[label] = c + 1
            clean_text = text.replace('\n', ' ').replace('\r', ' ')
            line = f"__label__{label} {clean_text}\n"
            out_f.write(line)


def train_fasttext(
    train_path: Path,
    model_path: Path,
    lr: float = 0.1,
    epoch: int = 5,
    dim: int = 128,
) -> None:
    if fasttext is None:
        raise ImportError("fasttext is not installed. Please `pip install fasttext`.")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model = fasttext.train_supervised(  # type: ignore[attr-defined]
        input=str(train_path),
        lr=lr,
        epoch=epoch,
        dim=dim,
        wordNgrams=2,
        loss="softmax",
    )
    model.save_model(str(model_path))  # type: ignore[attr-defined]


def main() -> None:
    train_file = DATASET_DIR / "classifier_training.txt"
    build_training_file(train_file)

    model_file = OUT_DIR / "domain_classifier.bin"
    train_fasttext(train_file, model_file)
    print(f"Saved fastText classifier to: {model_file}")


if __name__ == "__main__":
    main()


