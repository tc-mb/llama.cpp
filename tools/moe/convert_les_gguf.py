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
  convert_les_gguf.py pack   --model <in.gguf> --out <out.gguf>
  convert_les_gguf.py verify --model <in.gguf> --packed <out.gguf>
  convert_les_gguf.py probe  --packed <out.gguf>

The peak memory is one layer of experts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# tools/moe/convert_les_gguf.py -> parents[2] = repository root
LLAMA_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LLAMA_ROOT / "gguf-py"))

import numpy as np  # noqa: E402
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter  # noqa: E402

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


def scan(source: GGUFReader) -> tuple[dict[int, list], list, str, int, int]:
    """Split the model into resident tensors and the routed families of each layer."""
    arch_field = source.fields.get("general.architecture")
    if arch_field is None:
        raise PackError("source gguf has no general.architecture")
    arch = str(arch_field.contents())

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
            if len(shape) < 3:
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

    used_field = source.fields.get(f"{arch}.expert_used_count")
    n_expert_used = int(used_field.contents()) if used_field is not None else 0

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
        by_family = {family: tensor for family, tensor, _, _ in families}
        if GATE_UP_FAMILY in by_family:
            gate_up = [int(v) for v in by_family[GATE_UP_FAMILY].shape]
            if len(gate_up) < 2 or gate_up[1] % 2:
                raise PackError(
                    f"layer {layer}: {GATE_UP_FAMILY} shape {gate_up} is not a fused gate/up width")
            n_ff_exp = gate_up[1] // 2
        else:
            gate = [int(v) for v in by_family["ffn_gate_exps"].shape]
            n_ff_exp = gate[1] if len(gate) > 1 else 0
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
    src = Path(args.model).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    if not src.exists():
        raise PackError(f"source gguf not found: {src}")
    if out.exists() and not args.force:
        raise PackError(f"output exists: {out} (pass --force to overwrite)")

    source = GGUFReader(src)
    experts, resident, arch, n_expert, n_expert_used = scan(source)
    layout = build_layout(experts, n_expert, n_expert_used)
    check_layout(layout, None)

    writer = GGUFWriter(out, arch, use_temp_file=True)
    writer.add_custom_alignment(REGION_ALIGN)

    from gguf import GGUFValueType

    scrubbed = []
    for name, field in source.fields.items():
        if name == "general.architecture" or name.startswith("GGUF."):
            continue
        if name == "general.alignment" or name.startswith("les.moe."):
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

    # Resident tensors first: the load-time prefetch bound is the first expert region.
    for tensor in resident:
        writer.add_tensor(tensor.name, tensor.data, raw_shape=tensor.data.shape,
                          raw_dtype=tensor.tensor_type, tensor_endianess=source.endianess)

    total_expert_bytes = 0
    for layer_entry in layout["layers"]:
        layer = layer_entry["layer"]
        group = layer_entry["groups"][0]
        block = interleave(layer_layout(experts[layer]), n_expert)
        total_expert_bytes += block.nbytes
        writer.add_tensor(group["tensor_name"], block.reshape(n_expert, 1, 1, group["expert_stride"]),
                          raw_shape=(n_expert, 1, 1, group["expert_stride"]),
                          raw_dtype=GGMLQuantizationType.I8)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"arch={arch}  resident_tensors={len(resident)}  layers={len(layout['layers'])}")
    print(f"expert_bytes={total_expert_bytes / 2**30:.2f} GiB  output={out} "
          f"({out.stat().st_size / 2**30:.2f} GiB)")
    return 0


# ---------------------------------------------------------------------------------------------
# verify / probe
# ---------------------------------------------------------------------------------------------

def verify(args: argparse.Namespace) -> int:
    """Byte-compare: resident tensors against the source, each expert region against its interleave."""
    src = Path(args.model).expanduser().resolve()
    packed_path = Path(args.packed).expanduser().resolve()

    source = GGUFReader(src)
    experts, resident, _, n_expert, n_expert_used = scan(source)

    packed = GGUFReader(packed_path)
    by_name = {t.name: t for t in packed.tensors}

    field = packed.fields.get("les.moe.layout")
    if field is None:
        print("packed file has no les.moe.layout")
        return 1
    layout = json.loads(str(field.contents()))
    try:
        check_layout(layout, by_name)
    except PackError as error:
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
        if other.tensor_type != tensor.tensor_type or other.n_bytes != tensor.n_bytes:
            print(f"type/size differs: {tensor.name} {other.tensor_type.name}/{other.n_bytes} != "
                  f"{tensor.tensor_type.name}/{tensor.n_bytes}")
            bad += 1
            continue
        if not np.array_equal(np.asarray(tensor.data).view(np.uint8),
                              np.asarray(other.data).view(np.uint8)):
            print(f"bytes differ: {tensor.name}")
            bad += 1
            continue
        checked += 1

    layout_layers = {int(entry["layer"]): entry for entry in layout["layers"]}
    if set(layout_layers) != set(experts):
        print(f"layer set differs: layout {sorted(layout_layers)} != source {sorted(experts)}")
        bad += 1

    for layer_entry in layout["layers"]:
        layer = int(layer_entry["layer"])
        if layer not in experts:
            print(f"layout layer {layer} is not in the source")
            bad += 1
            continue
        group = layer_entry["groups"][0]
        families = layer_layout(experts[layer])
        want_names = [family for family, _, _, _ in families]
        have_names = [tensor["tensor_family"] for tensor in group["tensors"]]
        if have_names != want_names:
            print(f"layer {layer}: projection names {have_names} != {want_names}")
            bad += 1
        by_family = {tensor["tensor_family"]: tensor for tensor in group["tensors"]}
        for family, tensor, offset, per_expert in families:
            entry = by_family.get(family)
            if entry is None:
                continue
            want_ne = [int(v) for v in tensor.shape[:2]]
            have_ne = [int(v) for v in entry.get("ne", [])]
            if have_ne != want_ne:
                print(f"layer {layer} {family}: ne {have_ne} != source {want_ne}")
                bad += 1
            if entry.get("type") != tensor.tensor_type.name:
                print(f"layer {layer} {family}: type {entry.get('type')} != {tensor.tensor_type.name}")
                bad += 1
            if int(entry["offset_in_expert"]) != offset or int(entry["bytes_per_expert"]) != per_expert:
                print(f"layer {layer} {family}: offset/bytes "
                      f"{entry['offset_in_expert']}/{entry['bytes_per_expert']} != {offset}/{per_expert}")
                bad += 1
        want_stride = sum(per_expert for _, _, _, per_expert in families)
        if int(group["expert_stride"]) != want_stride:
            print(f"layer {layer}: expert_stride {group['expert_stride']} != {want_stride}")
            bad += 1
        want = interleave(families, n_expert)
        info = by_name[group["tensor_name"]]
        have = np.asarray(info.data).view(np.uint8).reshape(want.shape)
        if not np.array_equal(want, have):
            row = int(np.argwhere((want != have).any(axis=1))[0][0])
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
    reader = GGUFReader(path)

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
    p_pack.add_argument("--model", required=True, help="source gguf with inline experts")
    p_pack.add_argument("--out", required=True, help="output gguf")
    p_pack.add_argument("--force", action="store_true", help="overwrite the output")
    p_pack.set_defaults(func=pack)

    p_verify = commands.add_parser("verify", help="byte-compare the repack against its source")
    p_verify.add_argument("--model", required=True)
    p_verify.add_argument("--packed", required=True)
    p_verify.set_defaults(func=verify)

    p_probe = commands.add_parser("probe", help="print the per-layer budget from the header")
    p_probe.add_argument("--packed", required=True)
    p_probe.set_defaults(func=probe)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
