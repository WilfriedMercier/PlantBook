"""Build the bundled search index from the pinned multilingual model."""

import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path

import torch
from executorch.runtime import Runtime
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/paraphrase-multilingual-minilm/xnnpack/finetuned_minilm_l12_v2_8da4w.pte"
TOKENIZER = ROOT / "models/paraphrase-multilingual-minilm/tokenizer.json"
OUTPUT = ROOT / "models/android-assets/plant-index.json"
TOKENIZER_SHA = "cad551d5600a84242d0973327029452a1e3672ba6313c2a3c3d69c4310e12719"
EXPORT_SHA = "d16152c65d11ab50d9e92c7452da214d5fedf29afa18c6f52142ff750f2c00d4"
MAX_TOKENS = 96
OVERLAP_WORDS = 12


def verify_hash(path: Path, expected: str) -> None:
    digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Unexpected checksum: {path}")


def split_text(text: str, title: str, tokenizer: Tokenizer) -> list[str]:
    words = re.findall(r"\S+", text)
    chunks: list[str] = []
    current: list[str] = []
    prefix = f"{title} : "
    for word in words:
        if len(tokenizer.encode(prefix + word, add_special_tokens=False).ids) > MAX_TOKENS:
            raise ValueError(f"A word exceeds the model limit: {word[:80]}")
        candidate = prefix + " ".join([*current, word])
        if len(tokenizer.encode(candidate, add_special_tokens=False).ids) > MAX_TOKENS:
            chunks.append(prefix + " ".join(current))
            current = current[-OVERLAP_WORDS:]
            while current and len(tokenizer.encode(
                prefix + " ".join([*current, word]), add_special_tokens=False
            ).ids) > MAX_TOKENS:
                current.pop(0)
        current.append(word)
    if current:
        chunks.append(prefix + " ".join(current))
    return chunks


def main() -> None:
    verify_hash(MODEL, EXPORT_SHA)
    verify_hash(TOKENIZER, TOKENIZER_SHA)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    articles = json.loads((ROOT / "models/source-articles.json").read_text())
    extraction_sha = hashlib.file_digest(
        (ROOT / "scripts/extract-wikipedia-text.cjs").open("rb"), "sha256"
    ).hexdigest()
    if not articles or any(article.get("extractionSha256") != extraction_sha for article in articles):
        raise ValueError("Article extraction is out of date; rerun extract-wikipedia-text.cjs.")
    chunks = []
    for article in articles:
        text = "\n".join(article["paragraphs"])
        for chunk in split_text(text, article["title"], tokenizer):
            chunks.append({"articleId": article["articleId"], "text": chunk})
    if not chunks:
        raise ValueError("No searchable article chunks were generated.")

    torch.set_num_threads(2)
    package = importlib.util.find_spec("executorch")
    if package is None or not package.submodule_search_locations:
        raise RuntimeError("The ExecuTorch Python package is not installed.")
    kernels = Path(next(iter(package.submodule_search_locations))) / "kernels/quantized/libquantized_ops_aot_lib.so"
    torch.ops.load_library(str(kernels))
    program = Runtime.get().load_program(str(MODEL))
    method = program.load_method("forward")
    with torch.inference_mode():
        for offset, item in enumerate(chunks):
            token_ids = tokenizer.encode(item["text"], add_special_tokens=True).ids
            if len(token_ids) <= 2 or len(token_ids) > MAX_TOKENS + 2:
                raise ValueError("An article chunk is empty or exceeds the model limit.")
            ids = torch.tensor([token_ids], dtype=torch.int64)
            output = method.execute((ids, torch.ones_like(ids)))[0]
            embedding = output.flatten().tolist()
            if len(embedding) != 384 or not all(math.isfinite(value) for value in embedding):
                raise ValueError("The model returned an invalid embedding.")
            item["embedding"] = embedding
            if (offset + 1) % 20 == 0 or offset + 1 == len(chunks):
                print(f"Embedded {offset + 1}/{len(chunks)} chunks", flush=True)

    index = {
        "modelSha256": EXPORT_SHA,
        "tokenizerSha256": TOKENIZER_SHA,
        "extractionSha256": extraction_sha,
        "precomputeSha256": hashlib.file_digest(Path(__file__).open("rb"), "sha256").hexdigest(),
        "articles": [{"articleId": item["articleId"], "sha256": item["sha256"]} for item in articles],
        "chunks": chunks,
    }
    index["indexSha256"] = hashlib.sha256(
        json.dumps(index, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")))
    print(f"Wrote {len(chunks)} chunks to {OUTPUT}")


if __name__ == "__main__":
    main()
