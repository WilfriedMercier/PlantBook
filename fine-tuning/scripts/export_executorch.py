#!/usr/bin/env python3
"""Export a sentence-embedding model (mean-pooled, L2-normalized) to ExecuTorch .pte.

Pipeline (per model):
  1. Load HF model (AutoModel) + wrap with mean pooling + L2 normalization so the
     exported graph maps (input_ids, attention_mask) -> [1, 384] embedding directly.
  2. Optional embedding-table quantization (--quant-embeddings int4): the word
     embedding table is 96M of the 118M params (82% of fp32 bytes) and is NOT a
     Linear layer, so torchao never touches it. We replace it with a packed-int4
     (per-group-32, 2 nibbles/byte) table + a 256x2 unpack LUT gathered via
     F.embedding -- pure core-ATen ops, no bit-shifts (aten.__rshift__ is not in
     the Core ATen opset and fails edge verification).
  3. Optional 8da4w/8da8w quantization via torchao
     (int8 dynamic activations per-token, int4/int8 weights) applied with
     quantize_() BEFORE export -- this is the ExecuTorch-recommended flow.
  4. torch.export.export() with STATIC batch=1 and dynamic seq axis. Batch is
     static because (a) on-device inference encodes one query at a time, (b) the
     reference .pte signature is [1, seq], and (c) the XNNPACK reshape visitor
     rejects reshapes with 2 dynamic dims (batch+seq).
  5. to_edge_transform_and_lower() with the XNNPACK partitioner.
  6. to_executorch() -> .pte file.
  7. Optional ONNX export (torch.onnx.export, legacy) for cross-validation with
     onnxruntime. NOTE: ExecuTorch has no ONNX importer; the supported path is
     torch.export -> .pte. ONNX is produced here only as an intermediate
     numerical-parity reference.

Run with the precompute-env python (has executorch + torchao):
  models/precompute-env/bin/python fine-tuning/scripts/export_executorch.py \
      --model-path models/source-minilm \
      --out fine-tuning/models/executorch/baseline.pte \
      --precision 8da4w --quant-embeddings int4 \
      --onnx fine-tuning/models/executorch/baseline_fp32.onnx

Usage:
  --precision {fp32,8da4w,8da8w}
  --quant-embeddings {none,int4}   word-embedding table quantization
  --emb-group-size 32              int4 group size within each embedding row
  --max-seq 128                    maximum sequence length (dynamic axis bound)
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class MeanPoolingEncoder(torch.nn.Module):
    """Wraps an AutoModel: (input_ids, attention_mask) -> L2-normalized mean-pooled embedding."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        summed = torch.sum(token_embeddings * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        emb = summed / counts
        return F.normalize(emb, p=2, dim=1)


class QuantizedEmbeddingInt4(torch.nn.Module):
    """Packed int4 embedding table (per-group symmetric quantization).

    Storage per row: D/2 uint8 bytes (two int4 nibbles per byte) + D/G fp32 scales,
    where G = group size. Unpacking uses a 256x2 LUT gathered with F.embedding so
    the exported graph only contains core-ATen ops (no bitwise shifts, which are
    not in the Core ATen opset).

    Drop-in replacement for nn.Embedding in inference mode: forward(ids) returns
    dequantized fp32 vectors of shape [B, S, D].
    """

    def __init__(self, weight, group_size=32):
        super().__init__()
        V, D = weight.shape
        assert D % group_size == 0 and D % 2 == 0
        w = weight.detach().float()
        wg = w.view(V, D // group_size, group_size)
        scale = torch.clamp(wg.abs().amax(dim=2) / 7.0, min=1e-8)   # [V, G]
        q = torch.round(wg / scale.unsqueeze(-1)).clamp(-7, 7).to(torch.int8)
        q = q.view(V, D)
        lo = (q[:, 0::2] & 0xF).to(torch.uint8)
        hi = (q[:, 1::2] & 0xF).to(torch.uint8)
        packed = lo | (hi << 4)                                       # [V, D//2] uint8
        lut = torch.zeros(256, 2)
        for byte in range(256):
            lo_n, hi_n = byte & 0xF, byte >> 4
            lut[byte, 0] = lo_n - 16 if lo_n >= 8 else lo_n
            lut[byte, 1] = hi_n - 16 if hi_n >= 8 else hi_n
        self.register_buffer("packed", packed)
        self.register_buffer("scale", scale)                          # [V, G] fp32
        self.register_buffer("lut", lut)                              # [256, 2] fp32
        self.group_size = group_size
        self.D = D

    def forward(self, ids):
        packed = F.embedding(ids, self.packed)                        # uint8 [B,S,D/2]
        pair = F.embedding(packed.to(torch.int64), self.lut)           # [B,S,D/2,2] fp32
        q = pair.reshape(*packed.shape[:-1], self.D)                   # [B,S,D]
        s = F.embedding(ids, self.scale)                              # [B,S,G]
        s = s.unsqueeze(-1).expand(*s.shape, self.group_size)
        s = s.reshape(*s.shape[:-2], self.D)                           # [B,S,D]
        return q * s


def build_model_schema_json(max_seq, embedding_dim=384):
    """Build the ModelSpec JSON for the get_model_schema companion method.

    Format matches react-native-executorch's C++ parser (cpp/core/schema.cpp):
    nlohmann::json deserialization of ModelSpec<ConcreteDim>.
    """
    import json
    seq_range = {"kind": "range", "range": {"min": 1, "max": max_seq, "step": 1}}
    batch_const = {"kind": "constant", "value": 1}
    dim_const = {"kind": "constant", "value": embedding_dim}
    schema = {
        "forward": {
            "inputs": [
                {"kind": "Tensor", "dtype": "int64", "shape": [batch_const, seq_range]},
                {"kind": "Tensor", "dtype": "int64", "shape": [batch_const, seq_range]},
            ],
            "outputs": [
                {"kind": "Tensor", "dtype": "float32", "shape": [batch_const, dim_const]},
            ],
            "runtimeConstraints": [
                {
                    "kind": "equality",
                    "dims": [
                        {"paramSide": "input", "tensorIdx": 0, "dimIdx": 1},
                        {"paramSide": "input", "tensorIdx": 1, "dimIdx": 1},
                    ],
                },
            ],
        },
    }
    return json.dumps(schema)


def export_pte(encoder, out_path, max_seq, verbose=True):
    from executorch.exir import to_edge_transform_and_lower
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner

    # Static batch=1 (on-device usage + reference .pte signature + XNNPACK
    # reshape visitor limitation), dynamic seq axis.
    input_ids = torch.randint(0, 1000, (1, max_seq), dtype=torch.int64)
    attention_mask = torch.ones(1, max_seq, dtype=torch.int64)

    seq_dim = torch.export.Dim("seq", min=1, max=max_seq)
    dynamic_shapes = {
        "input_ids": {1: seq_dim},
        "attention_mask": {1: seq_dim},
    }

    if verbose:
        print("  torch.export.export() ...", flush=True)
    t0 = time.time()
    exported = torch.export.export(
        encoder, (input_ids, attention_mask), dynamic_shapes=dynamic_shapes
    )
    if verbose:
        print(f"  exported in {time.time()-t0:.1f}s", flush=True)

    # Companion schema method for react-native-executorch: without it, the
    # runtime reads all dimensions as 'constant' from MethodMeta and rejects
    # the dynamic sequence axis.
    schema_json = build_model_schema_json(max_seq)
    constant_methods = {"get_model_schema": schema_json}

    if verbose:
        print("  to_edge_transform_and_lower(XNNPACK) ...", flush=True)
    t0 = time.time()
    edge = to_edge_transform_and_lower(
        exported,
        partitioner=[XnnpackPartitioner()],
        constant_methods=constant_methods,
    )
    if verbose:
        print(f"  lowered in {time.time()-t0:.1f}s", flush=True)

    if verbose:
        print("  to_executorch() ...", flush=True)
    t0 = time.time()
    exec_prog = edge.to_executorch()
    if verbose:
        print(f"  executorch program built in {time.time()-t0:.1f}s", flush=True)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        exec_prog.write_to_file(f)
    if verbose:
        size_mb = out_path.stat().st_size / 1e6
        print(f"  wrote {out_path} ({size_mb:.1f} MB)", flush=True)
    return out_path


def export_onnx(encoder, onnx_path, max_seq):
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    input_ids = torch.randint(0, 1000, (1, max_seq), dtype=torch.int64)
    attention_mask = torch.ones(1, max_seq, dtype=torch.int64)
    kwargs = dict(
        input_names=["input_ids", "attention_mask"],
        output_names=["embedding"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "embedding": {0: "batch"},
        },
        opset_version=17,
    )
    try:
        # dynamo=True is the default in torch>=2.9 but requires onnxscript
        torch.onnx.export(
            encoder, (input_ids, attention_mask), str(onnx_path),
            dynamo=True, **kwargs,
        )
    except ModuleNotFoundError:
        print("  onnxscript not installed; falling back to legacy TorchScript ONNX exporter",
              flush=True)
        torch.onnx.export(
            encoder, (input_ids, attention_mask), str(onnx_path),
            dynamo=False, **kwargs,
        )
    size_mb = onnx_path.stat().st_size / 1e6
    print(f"  wrote {onnx_path} ({size_mb:.1f} MB)", flush=True)
    return onnx_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out", required=True, help="output .pte path")
    parser.add_argument("--precision", choices=["fp32", "8da4w", "8da8w"], default="fp32")
    parser.add_argument("--quant-embeddings", choices=["none", "int4"], default="none",
                        help="quantize the word embedding table (82%% of fp32 bytes)")
    parser.add_argument("--emb-group-size", type=int, default=32)
    parser.add_argument("--torchao-version", type=int, default=2,
                        help="torchao quant config version (1=legacy decomposition, "
                             "avoids aten._int_mm which fails edge verification)")
    parser.add_argument("--onnx", default=None, help="optional ONNX output path")
    parser.add_argument("--max-seq", type=int, default=128)
    parser.add_argument("--skip-pte", action="store_true", help="only export ONNX")
    args = parser.parse_args()

    print(f"Loading model from {args.model_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModel.from_pretrained(args.model_path)
    model.eval()

    if args.quant_embeddings == "int4":
        print(f"Quantizing word embedding table to packed int4 "
              f"(group_size={args.emb_group_size}) ...", flush=True)
        we = model.embeddings.word_embeddings
        model.embeddings.word_embeddings = QuantizedEmbeddingInt4(
            we.weight, group_size=args.emb_group_size
        )
        n_bytes_fp32 = we.weight.numel() * 4
        n_bytes_q = (model.embeddings.word_embeddings.packed.numel()
                     + model.embeddings.word_embeddings.scale.numel() * 4)
        print(f"  word embeddings: {n_bytes_fp32/1e6:.1f} MB fp32 -> "
              f"{n_bytes_q/1e6:.1f} MB int4+scales", flush=True)

    encoder = MeanPoolingEncoder(model)
    encoder.eval()

    if args.precision in ("8da4w", "8da8w"):
        from torchao.quantization import quantize_
        from torchao.quantization.granularity import PerGroup

        if args.precision == "8da4w":
            from torchao.quantization import Int8DynamicActivationIntxWeightConfig
            print("Applying 8da4w quantization (int8 dyn acts, int4 weights, group=32) ...",
                  flush=True)
            config = Int8DynamicActivationIntxWeightConfig(
                weight_dtype=torch.int4,
                weight_granularity=PerGroup(32),
                version=args.torchao_version,
            )
        else:
            # NOTE: Int8DynamicActivationInt8WeightConfig (v2) decomposes to
            # aten._int_mm, which is NOT in the Core ATen opset and fails edge
            # verification. Use the intx workflow with int8 weights instead --
            # same op pattern as 8da4w (which exports cleanly), per-output-channel
            # (axis=0) weight scales = standard 8da8w.
            from torchao.quantization import Int8DynamicActivationIntxWeightConfig
            from torchao.quantization.granularity import PerAxis
            print("Applying 8da8w quantization (int8 dyn acts, int8 weights, per-channel) ...",
                  flush=True)
            config = Int8DynamicActivationIntxWeightConfig(
                weight_dtype=torch.int8,
                weight_granularity=PerAxis(axis=0),
                version=args.torchao_version,
            )
        quantize_(encoder, config)
        print("  quantization applied", flush=True)

    # Sanity check in eager mode before export
    with torch.no_grad():
        ids = torch.randint(0, 1000, (1, 16), dtype=torch.int64)
        mask = torch.ones(1, 16, dtype=torch.int64)
        emb = encoder(ids, mask)
        print(f"  eager sanity check: emb shape {tuple(emb.shape)}, "
              f"norm[0]={emb[0].norm().item():.4f}", flush=True)

    if args.onnx:
        if args.precision != "fp32":
            print("  WARNING: skipping ONNX export for quantized model "
                  "(legacy ONNX exporter cannot trace quantized modules)", flush=True)
        else:
            print("Exporting ONNX (for cross-validation only) ...", flush=True)
            export_onnx(encoder, args.onnx, args.max_seq)

    if not args.skip_pte:
        print(f"Exporting .pte ({args.precision}, embeddings={args.quant_embeddings}) ...",
              flush=True)
        export_pte(encoder, args.out, args.max_seq)

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
