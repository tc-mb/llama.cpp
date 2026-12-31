#!/usr/bin/env python3
"""GGUF -> GGUF: rewrite a model's routed MoE experts into the LES single-file layout.

Why this exists
---------------
Streaming experts from the LES runtime reads one expert with a single `preadv`, so the
`gate|up|down` bytes of an expert have to be contiguous in the file. A standard GGUF
stores the families separately (`ffn_up_exps` expert e is n_expert experts away from
`ffn_gate_exps`), which would be three scattered reads per expert.

This script only reorders bytes: it does not dequantize, requantize or change any
numeric value. The resident tensors and the expert bytes of the output file are
byte-identical to the input; `verify` checks exactly that.

Usage
-----
  convert_les_gguf.py pack   --model <in.gguf> [<shard.gguf> ...] --out <out.gguf>
  convert_les_gguf.py verify --model <in.gguf> [<shard.gguf> ...] --packed <out.gguf>
  convert_les_gguf.py probe  --packed <out.gguf>

The peak memory is one layer of experts.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

# tools/moe/convert_les_gguf.py -> parents[2] = repository root
LLAMA_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LLAMA_ROOT / "gguf-py"))

import numpy as np  # noqa: E402
from gguf import GGMLQuantizationType, GGUFEndian, GGUFReader, GGUFValueType, GGUFWriter, ReaderField, ReaderTensor  # noqa: E402

# The routed families of one expert. The merged form (gate_up) is its own family.
GATE_UP_FAMILY = "ffn_gate_up_exps"
SPLIT_FAMILIES = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
ALL_FAMILIES = SPLIT_FAMILIES + (GATE_UP_FAMILY,)

# LES format: each tensor family inside one expert is aligned to 32 bytes.
TENSOR_ALIGN = 32
# Alignment of the tensor data, written into general.alignment.
#
# The start of the expert region has to be page aligned so that reads do not cross an
# extra page at either end.
REGION_ALIGN = 4096

LAYOUT_KIND = "expert_major_packed"
LAYOUT_VERSION = 1
CARRIER_NAME = "blk.{layer}.moe_exps_packed.weight"

# Capabilities an engine has to implement to use this file.
REQUIRES = ["moe.expert_major_packed_v1"]

# Debug metadata some quantizers write that inference never reads.
SCRUB_PREFIXES = (
    "quantize.",
)


class PackError(SystemExit):
    pass


@dataclass
class Source:
    paths: list[Path]
    fields: dict[str, ReaderField]
    tensors: list[ReaderTensor]
    endianess: GGUFEndian


def read_little_endian(path: Path) -> GGUFReader:
    reader = GGUFReader(path)
    # The I8 carrier preserves the raw bytes of each quantized block.
    if reader.endianess != GGUFEndian.LITTLE:
        raise PackError(f"{path}: LES requires little-endian GGUF")
    return reader


def open_source(model_paths: list[str]) -> Source:
    paths = []
    for value in model_paths:
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise PackError(f"source gguf not found: {path}")
        paths.append(path)

    if len(set(paths)) != len(paths):
        raise PackError("source gguf paths contain duplicates")

    readers = [read_little_endian(path) for path in paths]
    if len(readers) > 1 or "split.count" in readers[0].fields or "split.no" in readers[0].fields:
        for path, reader in zip(paths, readers):
            count = reader.fields.get("split.count")
            if count is None:
                raise PackError(f"{path}: missing split.count")
            expected = count.contents()
            if expected != len(readers):
                raise PackError(f"{path}: shard count mismatch (split.count={expected}, supplied={len(readers)})")
            if "split.no" not in reader.fields:
                raise PackError(f"{path}: missing split.no")
        shards = sorted(zip(paths, readers), key=lambda pair: pair[1].fields["split.no"].contents())
        if any(reader.fields["split.no"].contents() != i for i, (_, reader) in enumerate(shards)):
            raise PackError("source shards are not one complete split set")
        paths = [path for path, _ in shards]
        readers = [reader for _, reader in shards]

    fields = readers[0].fields
    arch_field = fields.get("general.architecture")
    if arch_field is None or arch_field.types != [GGUFValueType.STRING]:
        raise PackError("source general.architecture must be a string")
    arch = arch_field.contents()
    keys = ["general.architecture", f"{arch}.expert_count", f"{arch}.expert_used_count",
            f"{arch}.block_count", f"{arch}.embedding_length", f"{arch}.expert_feed_forward_length"]
    for path, reader in zip(paths[1:], readers[1:]):
        for key in keys:
            field = reader.fields.get(key)
            if field is not None and (key not in fields or field.types != fields[key].types
                                      or field.contents() != fields[key].contents()):
                raise PackError(f"{path}: {key} differs from the first source shard")

    tensors = []
    seen = set()
    for reader in readers:
        for tensor in reader.tensors:
            if tensor.name in seen:
                raise PackError(f"duplicate tensor across source shards: {tensor.name}")
            seen.add(tensor.name)
            tensors.append(tensor)

    for path, reader in zip(paths, readers):
        split_tensors = reader.fields.get("split.tensors.count")
        if split_tensors is not None and (split_tensors.types != [GGUFValueType.INT32]
                                          or len(tensors) != split_tensors.contents()):
            raise PackError(f"{path}: split.tensors.count={split_tensors.contents()}, found {len(tensors)} tensors")

    return Source(paths, fields, tensors, readers[0].endianess)


# ---------------------------------------------------------------------------------------------
# Reading the source
# ---------------------------------------------------------------------------------------------

def family_of(tensor_name: str) -> tuple[int, str] | None:
    """`blk.7.ffn_up_exps.weight` -> (7, "ffn_up_exps"); None for non-routed tensors."""
    if not tensor_name.startswith("blk.") or not tensor_name.endswith(".weight"):
        return None
    body = tensor_name[len("blk."):-len(".weight")]
    layer_text, _, family = body.partition(".")
    if family not in ALL_FAMILIES or not layer_text.isdigit():
        return None
    return int(layer_text), family


def scan(source: Source) -> tuple[dict[int, list], list, str, int, int]:
    """Split the model into resident tensors and the routed families of each layer."""
    arch = str(source.fields["general.architecture"].contents())

    experts: dict[int, list] = {}
    resident = []
    for tensor in source.tensors:
        parsed = family_of(tensor.name)
        if parsed is None:
            resident.append(tensor)
            continue
        layer, family = parsed
        experts.setdefault(layer, []).append((family, tensor))

    if not experts:
        raise PackError(
            "source gguf has no routed expert tensors "
            f"({', '.join(ALL_FAMILIES)}) - nothing to repack")

    # The expert axis must be the last dimension and every expert must have the same
    # number of bytes.
    n_expert = None
    for layer, families in experts.items():
        for family, tensor in families:
            shape = [int(v) for v in tensor.shape]
            if len(shape) != 3 or min(shape) <= 0:
                raise PackError(f"'{tensor.name}' has shape {shape}, expected an expert axis")
            if n_expert is None:
                n_expert = shape[-1]
            elif shape[-1] != n_expert:
                raise PackError(
                    f"'{tensor.name}' has {shape[-1]} experts but an earlier tensor has {n_expert}")
            if tensor.n_bytes % n_expert:
                raise PackError(
                    f"'{tensor.name}' byte size {tensor.n_bytes} is not divisible by {n_expert}")

    for layer, families in experts.items():
        names = [f for f, _ in families]
        if len(names) != len(set(names)):
            raise PackError(f"layer {layer} has duplicate expert tensors: {sorted(names)}")
        name_set = set(names)
        fused = name_set == {GATE_UP_FAMILY, "ffn_down_exps"}
        split = name_set == {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}
        if not fused and not split:
            raise PackError(
                f"layer {layer} has {sorted(names)}; expected "
                f"{GATE_UP_FAMILY}+ffn_down_exps or gate+up+down")

    for layer, families in experts.items():
        for family, tensor in families:
            per_expert = tensor.n_bytes // n_expert
            if per_expert % TENSOR_ALIGN:
                raise PackError(
                    f"'{tensor.name}': {per_expert} bytes per expert is not a multiple of {TENSOR_ALIGN}")

    count_field = source.fields.get(f"{arch}.expert_count")
    if count_field is not None and (count_field.types != [GGUFValueType.UINT32] or count_field.contents() != n_expert):
        raise PackError(f"expected {arch}.expert_count={n_expert} from the expert tensors")
    used_field = source.fields.get(f"{arch}.expert_used_count")
    if used_field is None or used_field.types != [GGUFValueType.UINT32] or not 1 <= used_field.contents() <= n_expert:
        raise PackError(f"expected {arch}.expert_used_count in [1, {n_expert}]")
    n_expert_used = int(used_field.contents())

    return experts, resident, arch, int(n_expert), n_expert_used


def layer_layout(families: list) -> list[tuple[str, "object", int, int]]:
    """Order the families of a layer and give each one's offset inside an expert.

    The order is fixed as gate | up | down (or down | gate_up) so that the output does not
    depend on the order of the tensors in the source file.
    """
    order = {name: index for index, name in enumerate(ALL_FAMILIES)}
    families = sorted(families, key=lambda item: order[item[0]])

    offset = 0
    out = []
    for family, tensor in families:
        per_expert = tensor.n_bytes // int(tensor.shape[-1])
        if offset % TENSOR_ALIGN:
            raise PackError(f"'{tensor.name}': offset {offset} inside an expert is misaligned")
        out.append((family, tensor, offset, per_expert))
        offset += per_expert
    return out


def interleave(families: list[tuple[str, "object", int, int]], n_expert: int) -> np.ndarray:
    """Interleave the families of a layer into one [n_expert, stride] expert-major block."""
    stride = sum(per_expert for _, _, _, per_expert in families)
    out = np.empty((n_expert, stride), dtype=np.uint8)
    for _, tensor, offset, per_expert in families:
        raw = np.ascontiguousarray(tensor.data).view(np.uint8).reshape(n_expert, per_expert)
        out[:, offset:offset + per_expert] = raw
    return out


# ---------------------------------------------------------------------------------------------
# pack
# ---------------------------------------------------------------------------------------------

def build_layout(experts: dict[int, list], n_expert: int, n_expert_used: int) -> dict:
    layers = []
    for layer in sorted(experts):
        families = layer_layout(experts[layer])
        stride = sum(per_expert for _, _, _, per_expert in families)
        by_family = dict(experts[layer])
        gate = by_family[GATE_UP_FAMILY] if GATE_UP_FAMILY in by_family else by_family["ffn_gate_exps"]
        n_embd, n_ff_exp = map(int, gate.shape[:2])
        if GATE_UP_FAMILY in by_family:
            if n_ff_exp % 2:
                raise PackError(f"'{gate.name}' merged gate/up dimension is not even")
            n_ff_exp //= 2
        for name, tensor in by_family.items():
            if tensor is gate:
                continue
            expected = (n_ff_exp, n_embd) if name == "ffn_down_exps" else (n_embd, n_ff_exp)
            if tuple(tensor.shape[:2]) != expected:
                raise PackError(f"'{tensor.name}' has shape {tensor.shape[:2]}, expected {expected}")
        layers.append({
            "layer": layer,
            "n_expert": n_expert,
            "n_expert_used": n_expert_used,
            "n_ff_exp": n_ff_exp,
            "groups": [{
                "expert_begin": 0,
                "expert_count": n_expert,
                "expert_stride": stride,
                "tensor_name": CARRIER_NAME.format(layer=layer),
                "tensors": [{
                    "tensor_family": family,
                    "offset_in_expert": offset,
                    "bytes_per_expert": per_expert,
                    "type": tensor.tensor_type.name,
                    "ne": [int(v) for v in tensor.shape[:2]],
                } for family, tensor, offset, per_expert in families],
            }],
        })
    return {
        "layout": LAYOUT_KIND,
        "alignment": REGION_ALIGN,
        "defaults": {"n_expert_used": n_expert_used},
        "layers": layers,
    }


def check_layout(layout: dict, tensors: dict | None) -> None:
    """Check the format invariants; run by both `pack` and `probe`/`verify`."""
    if layout.get("layout") != LAYOUT_KIND:
        raise PackError(f"layout '{layout.get('layout')}' is not '{LAYOUT_KIND}'")
    layers = layout.get("layers")
    if not layers:
        raise PackError("layout declares no layers")

    carriers = set()
    for layer in layers:
        n_expert = int(layer["n_expert"])
        covered = 0
        for group in layer["groups"]:
            begin = int(group["expert_begin"])
            count = int(group["expert_count"])
            stride = int(group["expert_stride"])
            if begin != covered:
                raise PackError(
                    f"layer {layer['layer']}: group starts at expert {begin}, expected {covered}")
            if count <= 0 or begin + count > n_expert:
                raise PackError(
                    f"layer {layer['layer']}: group [{begin},+{count}) exceeds n_expert={n_expert}")
            if stride % TENSOR_ALIGN:
                raise PackError(
                    f"layer {layer['layer']}: expert_stride {stride} is not a multiple of {TENSOR_ALIGN}")

            names, total = set(), 0
            for tensor in group["tensors"]:
                family = tensor["tensor_family"]
                if family in names:
                    raise PackError(f"layer {layer['layer']}: duplicate tensor '{family}'")
                names.add(family)
                offset = int(tensor["offset_in_expert"])
                per_expert = int(tensor["bytes_per_expert"])
                if offset % TENSOR_ALIGN or per_expert % TENSOR_ALIGN:
                    raise PackError(
                        f"layer {layer['layer']}: '{family}' is not {TENSOR_ALIGN}-byte aligned")
                if offset + per_expert > stride:
                    raise PackError(
                        f"layer {layer['layer']}: '{family}' runs past expert_stride "
                        f"({offset}+{per_expert} > {stride})")
                total += per_expert
            if total != stride:
                raise PackError(
                    f"layer {layer['layer']}: tensors sum to {total} but expert_stride is {stride}")

            name = group["tensor_name"]
            carriers.add(name)
            if tensors is not None:
                info = tensors.get(name)
                if info is None:
                    raise PackError(f"layout references tensor '{name}' but the file has none")
                if info.tensor_type != GGMLQuantizationType.I8:
                    raise PackError(f"'{name}' is {info.tensor_type.name}, expected I8")
                want = stride * count
                if info.n_bytes != want:
                    raise PackError(f"'{name}': {info.n_bytes} bytes, expected {want}")

            covered = begin + count
        if covered != n_expert:
            raise PackError(
                f"layer {layer['layer']}: groups cover {covered} of {n_expert} experts")

    if tensors is None:
        return

    # Resident tensors must all come before the expert region: the load-time prefetch
    # bound is the offset of the first carrier.
    first_carrier = min(int(tensors[name].data_offset) for name in carriers)
    if first_carrier % REGION_ALIGN:
        raise PackError(
            f"expert region starts at {first_carrier}, not a multiple of {REGION_ALIGN}; "
            f"tensor data would be written with general.alignment={REGION_ALIGN}")
    for name, info in tensors.items():
        if name in carriers:
            continue
        end = int(info.data_offset) + info.n_bytes
        if end > first_carrier:
            raise PackError(
                f"resident tensor '{name}' ends at {end}, past the expert region at "
                f"{first_carrier}; resident tensors must come first")


def pack(args: argparse.Namespace) -> int:
    out = Path(args.out).expanduser().resolve()
    if out.exists() and not args.force:
        raise PackError(f"output exists: {out} (pass --force to overwrite)")

    source = open_source(args.model)
    if out.exists() and any(out.samefile(path) for path in source.paths):
        raise PackError(f"output cannot overwrite a source shard: {out}")
    experts, resident, arch, n_expert, n_expert_used = scan(source)
    layout = build_layout(experts, n_expert, n_expert_used)
    check_layout(layout, None)

    writer = GGUFWriter(out, arch)
    writer.add_custom_alignment(REGION_ALIGN)

    if f"{arch}.expert_count" not in source.fields:
        writer.add_uint32(f"{arch}.expert_count", n_expert)

    scrubbed = []
    for name, field in source.fields.items():
        if name == "general.architecture" or name.startswith("GGUF."):
            continue
        if name == "general.alignment" or name.startswith("les.moe.") or name.startswith("split."):
            continue
        if any(name.startswith(p) for p in SCRUB_PREFIXES):
            scrubbed.append(name)
            continue
        vtype = field.types[0]
        subtype = field.types[-1] if vtype == GGUFValueType.ARRAY else None
        writer.add_key_value(name, field.contents(), vtype, sub_type=subtype)

    if scrubbed:
        print(f"scrubbed {len(scrubbed)} KV: {', '.join(scrubbed)}")

    writer.add_uint32("les.moe.version", LAYOUT_VERSION)
    writer.add_array("les.moe.requires", REQUIRES)
    writer.add_string("les.moe.layout", json.dumps(layout, separators=(",", ":")))

    # Declare the layout first so the weights can be streamed straight to the output.
    for tensor in resident:
        writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype, tensor.n_bytes, tensor.tensor_type)

    total_expert_bytes = 0
    for layer in layout["layers"]:
        group = layer["groups"][0]
        shape = (n_expert, 1, 1, group["expert_stride"])
        size = n_expert * group["expert_stride"]
        writer.add_tensor_info(group["tensor_name"], shape, np.dtype(np.uint8), size, GGMLQuantizationType.I8)
        total_expert_bytes += size

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for tensor in resident:
        writer.write_tensor_data(tensor.data, tensor_endianess=source.endianess)
    for layer in layout["layers"]:
        writer.write_tensor_data(interleave(layer_layout(experts[layer["layer"]]), n_expert))
    writer.close()

    print(f"arch={arch}  resident_tensors={len(resident)}  layers={len(layout['layers'])}")
    print(f"expert_bytes={total_expert_bytes / 2**30:.2f} GiB  output={out} "
          f"({out.stat().st_size / 2**30:.2f} GiB)")
    return 0


# ---------------------------------------------------------------------------------------------
# verify / probe
# ---------------------------------------------------------------------------------------------

def first_different_byte(a: np.ndarray, b: np.ndarray) -> int | None:
    # Qwen4's per-layer embedding can exceed 10 GiB. Bound the comparison buffer.
    chunk = 16 * 1024 * 1024
    a = np.asarray(a).view(np.uint8).reshape(-1)
    b = np.asarray(b).view(np.uint8).reshape(-1)
    size = min(a.size, b.size)
    diff = np.empty(min(chunk, size), dtype=np.bool_)
    for start in range(0, size, chunk):
        end = min(start + chunk, size)
        block = diff[:end - start]
        np.not_equal(a[start:end], b[start:end], out=block)
        if block.any():
            return start + int(block.argmax())
    return None if a.size == b.size else size


def verify(args: argparse.Namespace) -> int:
    """Byte-compare: resident tensors against the source, each expert region against its interleave."""
    packed_path = Path(args.packed).expanduser().resolve()

    source = open_source(args.model)
    experts, resident, arch, n_expert, n_expert_used = scan(source)

    packed = read_little_endian(packed_path)
    split_fields = sorted(name for name in packed.fields if name.startswith("split."))
    if split_fields:
        raise PackError(f"packed file still declares split metadata: {', '.join(split_fields)}")
    by_name = {t.name: t for t in packed.tensors}

    metadata = {
        "general.architecture": ([GGUFValueType.STRING], arch),
        "general.alignment": ([GGUFValueType.UINT32], REGION_ALIGN),
        f"{arch}.expert_count": ([GGUFValueType.UINT32], n_expert),
        f"{arch}.expert_used_count": ([GGUFValueType.UINT32], n_expert_used),
        "les.moe.version": ([GGUFValueType.UINT32], LAYOUT_VERSION),
        "les.moe.requires": ([GGUFValueType.ARRAY, GGUFValueType.STRING], REQUIRES),
    }
    for key, (types, value) in metadata.items():
        field = packed.fields.get(key)
        if field is None or field.types != types or field.contents() != value:
            print(f"invalid packed metadata: expected {key}={value}")
            return 1

    field = packed.fields.get("les.moe.layout")
    if field is None or field.types != [GGUFValueType.STRING]:
        print("missing or invalid les.moe.layout string")
        return 1
    try:
        layout = json.loads(str(field.contents()))
        expected = build_layout(experts, n_expert, n_expert_used)
        if not isinstance(layout, dict) or any(layout.get(k) != v for k, v in expected.items()):
            print("packed layout differs from the source expert layout")
            return 1
        check_layout(layout, by_name)
        for layer in layout["layers"]:
            for group in layer["groups"]:
                carrier = by_name[group["tensor_name"]]
                if tuple(carrier.shape) != (group["expert_stride"], 1, 1, group["expert_count"]):
                    raise PackError(f"invalid carrier shape for {carrier.name}: {carrier.shape}")
    except (PackError, json.JSONDecodeError) as error:
        print(f"layout invalid: {error}")
        return 1

    bad = 0
    checked = 0

    for tensor in resident:
        other = by_name.get(tensor.name)
        if other is None:
            print(f"missing resident tensor: {tensor.name}")
            bad += 1
            continue
        if other.tensor_type != tensor.tensor_type or not np.array_equal(other.shape, tensor.shape):
            print(f"type/shape differs: {tensor.name} {other.tensor_type.name}/{other.shape} != "
                  f"{tensor.tensor_type.name}/{tensor.shape}")
            bad += 1
            continue
        if first_different_byte(tensor.data, other.data) is not None:
            print(f"bytes differ: {tensor.name}")
            bad += 1
            continue
        checked += 1

    for layer_entry in layout["layers"]:
        layer = layer_entry["layer"]
        group = layer_entry["groups"][0]
        want = interleave(layer_layout(experts[layer]), n_expert)
        info = by_name[group["tensor_name"]]
        have = np.asarray(info.data).view(np.uint8).reshape(want.shape)
        offset = first_different_byte(want, have)
        if offset is not None:
            row = offset // group["expert_stride"]
            print(f"{group['tensor_name']}: differs from the source interleave "
                  f"(first differing expert: {row})")
            bad += 1
            continue
        checked += 1

    if bad:
        print(f"FAILED: {bad} mismatches ({checked} checked)")
        return 1
    print(f"OK: {checked} byte-identical ({len(resident)} resident tensors + "
          f"{len(layout['layers'])} expert regions)")
    return 0


def probe(args: argparse.Namespace) -> int:
    """Header only: per-layer budget and layout summary."""
    path = Path(args.packed).expanduser().resolve()
    reader = read_little_endian(path)

    field = reader.fields.get("les.moe.layout")
    if field is None:
        raise PackError(f"{path} declares no les.moe.layout")

    layout = json.loads(str(field.contents()))
    by_name = {t.name: t for t in reader.tensors}
    check_layout(layout, by_name)

    carrier_names = {g["tensor_name"] for x in layout["layers"] for g in x["groups"]}
    per_layer = [{
        "layer": x["layer"],
        "n_expert": x["n_expert"],
        "n_expert_used": x["n_expert_used"],
        "bytes_per_slot": sum(int(g["expert_stride"]) for g in x["groups"]),
    } for x in layout["layers"]]

    resident_bytes = min(int(by_name[name].data_offset) for name in carrier_names)

    out = {
        "path": str(path),
        "arch": str(reader.fields["general.architecture"].contents()),
        "layout_version": int(reader.fields["les.moe.version"].contents())
        if "les.moe.version" in reader.fields else None,
        "layout": layout.get("layout"),
        "n_layer": len(per_layer),
        "bytes_per_slot_total": sum(x["bytes_per_slot"] for x in per_layer),
        "resident_bytes": resident_bytes,
        "resident_page_aligned": resident_bytes % REGION_ALIGN == 0,
        "expert_bytes": sum(int(by_name[name].n_bytes) for name in carrier_names),
        "layers": per_layer,
    }
    print(json.dumps(out, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Repack the routed MoE experts of a GGUF into the LES single-file layout")
    commands = parser.add_subparsers(dest="command", required=True)

    p_pack = commands.add_parser("pack", help="official gguf -> LES single-file gguf")
    p_pack.add_argument("--model", required=True, nargs="+",
                        help="one gguf, or every shard of one split gguf with inline experts")
    p_pack.add_argument("--out", required=True, help="output gguf")
    p_pack.add_argument("--force", action="store_true", help="overwrite the output")
    p_pack.set_defaults(func=pack)

    p_verify = commands.add_parser("verify", help="byte-compare the repack against its source")
    p_verify.add_argument("--model", required=True, nargs="+")
    p_verify.add_argument("--packed", required=True)
    p_verify.set_defaults(func=verify)

    p_probe = commands.add_parser("probe", help="print the per-layer budget from the header")
    p_probe.add_argument("--packed", required=True)
    p_probe.set_defaults(func=probe)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
