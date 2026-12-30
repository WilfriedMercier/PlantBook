import importlib.util
import json
import sys
from pathlib import Path

import torch
from executorch.runtime import Runtime
from tokenizers import Tokenizer

root = Path.cwd()
model = root / "models/paraphrase-multilingual-minilm/xnnpack/paraphrase_multilingual_minilm_l12_v2_xnnpack_8da4w.pte"
tokenizer = Tokenizer.from_file(str(root / "models/paraphrase-multilingual-minilm/tokenizer.json"))
tokenizer.no_truncation()
tokenizer.no_padding()

torch.set_num_threads(2)
package = importlib.util.find_spec("executorch")
if package is None or not package.submodule_search_locations:
    raise RuntimeError("The ExecuTorch Python package is not installed.")
kernels = Path(next(iter(package.submodule_search_locations))) / "kernels/quantized/libquantized_ops_aot_lib.so"
torch.ops.load_library(str(kernels))
method = Runtime.get().load_program(str(model)).load_method("forward")

embeddings = []
with torch.inference_mode():
    for query in sys.argv[1:]:
        token_ids = tokenizer.encode(f"<s> {query} </s>", add_special_tokens=False).ids
        if token_ids != tokenizer.encode(query, add_special_tokens=True).ids:
            raise ValueError(f"Query tokenizer configuration differs from indexing: {query}")
        ids = torch.tensor([token_ids], dtype=torch.int64)
        embeddings.append(method.execute((ids, torch.ones_like(ids)))[0].flatten().tolist())
print(json.dumps(embeddings))
