#!/usr/bin/env python3
"""
# hf2mobile.compile (QNN export -> HTP context binaries -> runnable EPContext graph)

The QNN export leaves two halves that do not yet know about each other: `subgraph{i}.onnx`, one
shape-static slab of decoder per file, and a main graph whose `EPContext` nodes are placeholders
with wiring but no payload. This module closes that gap on the host:

    subgraph{i}.onnx ──convert──> subgraph{i}.dlc ──generate──> subgraph{i}.bin   (HTP, offline)
                                                                      │
    inference.onnx (EPContext placeholders) ──────attach──────────────┘

and what comes out is a graph ONNXRuntime's QNN EP can run: each `EPContext` node points at its
compiled context binary, and the attentions, embedding and LM head around them stay on CPU.

`qnn-context-binary-generator` is a native binary, so unlike `qairt-converter` there is no script to
read — but the same work is reachable from `qti.aisw.tools.core.modules.context_bin_gen`, which is
what the CLI is a thin shell over. See `hf2mobile.qairt` for how the SDK is made importable.

    python -m hf2mobile.compile 2026-08-07__QNN__Qwen-Qwen3-0.6B --qnn_sdk_root playground/qairt-2.48.0.260626
"""

import argparse
import os
import shutil
from os import PathLike
from pathlib import Path
from typing import Dict, List, Sequence

import onnx_ir as ir

from .constant import CAUSALLM_INFERENCE_GRAPH, QNN_SUBGRAPH_DIR
from .qairt import bootstrap_sdk, convert_onnx_to_dlc, preload_backend_library
from .utils.logger import logger
from .utils.onnx_helper import load_onnx_ir, save_onnx_ir

__all__ = ["compile_context_binaries", "attach_context_binaries", "compile_qnn_export"]

# `EPContext` is read by ORT's QNN EP; `source` is what it matches on to claim the node.
EP_CONTEXT_OP = "EPContext"
EP_CONTEXT_DOMAIN = "com.microsoft"
EP_CONTEXT_SOURCE = "QNNExecutionProvider"
CONTEXT_BIN_DIR = "context_binaries"
SHARED_CONTEXT_NAME = "shared_context"


def _subgraph_paths(subgraph_dir: Path) -> List[Path]:
    """`subgraph{i}.onnx` in execution order — `sorted()` alone would put 10 before 2."""
    paths = sorted(subgraph_dir.glob("subgraph*.onnx"), key=lambda p: int("".join(c for c in p.stem if c.isdigit())))
    if not paths:
        raise FileNotFoundError(f"no `subgraph*.onnx` under {subgraph_dir}")
    return paths


def _static_input_shapes(onnx_path: Path, seq_len: int) -> Dict[str, List[int]]:
    """
    The graph's input shapes with every symbolic dimension pinned.

    The partitioned decode subgraphs carry `[1, L, hidden]` (and `[1, unk__n, hidden]` downstream of
    the first attention, where inference cannot see through `GroupQueryAttention`). HTP compiles for
    one shape, and the decode graph only ever runs one token, so `L` becomes `seq_len`.
    """
    graph = load_onnx_ir(onnx_path).graph
    return {
        value.name: [dim if isinstance(dim, int) else seq_len for dim in value.shape]
        for value in graph.inputs
        if value.shape is not None
    }


def _write_random_calibration(
    input_shapes: Dict[str, List[int]],
    calibration_dir: Path,
    samples: int,
    seed: int = 0,
) -> Path:
    """
    Random calibration data, and the `input_list` the quantizer reads it through.

    **The encodings this produces are meaningless.** Quantization ranges come from the activations
    the calibration data drives, and noise drives ranges that have nothing to do with the ones real
    tokens produce — the resulting model emits garbage. It exists to answer one question, "how fast
    is int8 on this hardware", without waiting for a real calibration set.

    Written as float32 regardless of the model's own precision: `use_native_input_files=False` (the
    default) tells the quantizer to read floats and convert as needed.
    """
    import numpy as np

    calibration_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    lines: List[str] = []
    for index in range(samples):
        entries = []
        for name, shape in input_shapes.items():
            raw = calibration_dir.joinpath(f"{name.replace('/', '_')}__{index}.raw")
            rng.standard_normal(tuple(shape), dtype=np.float32).tofile(raw)
            entries.append(f"{name}:={raw.resolve()}")
        lines.append(" ".join(entries))

    input_list = calibration_dir.joinpath("input_list.txt")
    input_list.write_text("\n".join(lines) + "\n")
    return input_list


def compile_context_binaries(
    export_dir: str | PathLike,
    *,
    qnn_sdk_root: str | PathLike | None = None,
    context_dir: str = CONTEXT_BIN_DIR,
    dsp_arch: str = "v79",
    seq_len: int = 1,
    float_bitwidth: int = 16,
    quantize: bool = False,
    calibration_samples: int = 8,
    weight_bitwidth: int = 8,
    act_bitwidth: int = 8,
    per_row: bool = False,
    per_channel: bool = False,
    weight_schema: str = "asymmetric",
    act_schema: str = "asymmetric",
    share_context: bool = False,
    only: Sequence[str] | None = None,
    resume: bool = False,
    vtcm_mb: int = 8,
    optimization_level: int = 3,
    keep_dlc: bool = False,
) -> Dict[str, Path]:
    """
    Compile every partitioned subgraph into an HTP context binary, offline on this host.

    Args:
        export_dir: a QNN export directory (holding `subgraphs/`).
        dsp_arch: HTP architecture of the target SoC — `v79` is Snapdragon 8 Elite (Galaxy S25).
            This has to match the phone: a context binary is compiled for one DSP generation and
            the runtime refuses to load someone else's.
        seq_len: query length the subgraphs are compiled for. The decode graph runs one token.
        float_bitwidth: 16 keeps the fp16 the exporter produced; the converter would otherwise
            upcast to fp32 (see `hf2mobile.qairt.convert_onnx_to_dlc`).
        only: compile just these graph names, leaving the rest of the directory alone. Two uses:
            resuming after a failure, and — the reason it exists — compiling one subgraph per
            process. The QAIRT quantizer does not release between graphs, so a 37-subgraph 4B model
            grows until the kernel kills it (measured: OOM on the 12th). A process per subgraph
            hands the memory back every time. The returned mapping then covers only what was asked
            for, so build the full `{name: binary}` for `attach_context_binaries` by globbing.
        resume: skip any subgraph that already has a `.bin`. Pair it with the per-subgraph loop:
            the loop builds the binaries, then one `resume=True` call with no `only` compiles
            nothing, finds the set complete, and wires the graph. Without it that final call
            recompiles all 37 subgraphs in one process — the OOM this all exists to dodge.
            Off by default because it cannot tell a stale binary from a current one: clear the
            context directory when you change quantization settings.
        share_context: put every graph into one QNN context instead of one binary each. The compiled
            graphs are identical; what changes is that the DSP stands a context up once rather than
            once per partition. Every entry of the returned mapping is then the same path, which is
            how `attach_context_binaries` knows to emit `main_context=1` on only the first node.
        vtcm_mb / optimization_level: HTP knobs, passed through as `vtcm_mb` and `O`.
        keep_dlc: keep the intermediate `.dlc` files. They are the same size as the binaries.
    Returns:
        `{graph name: context binary path}`, in execution order.
    """
    export_dir = Path(export_dir)
    subgraph_dir = export_dir.joinpath(QNN_SUBGRAPH_DIR)
    out_dir = export_dir.joinpath(context_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    root = bootstrap_sdk(qnn_sdk_root)
    # Must precede the first `generate`: the SDK dlopens this one by bare name.
    preload_backend_library("libQnnSystem.so", root)
    preload_backend_library("libQnnHtp.so", root)

    from qti.aisw.tools.core.modules.api import BackendType, ModelConfig
    from qti.aisw.tools.core.modules.context_bin_gen import ContextBinGen, ContextBinGenArgConfig, GenerateConfig

    def _generate(generator, dlcs: List[Path], graph_names: List[str], output_filename: str):
        """One `generate` call — several DLCs go in as several graphs of a single context."""
        return generator.generate(
            ContextBinGenArgConfig(
                backend=BackendType.HTP,
                model=[ModelConfig(path=str(p)) for p in dlcs] if len(dlcs) > 1 else ModelConfig(path=str(dlcs[0])),
                output_dir=str(out_dir),
                output_filename=output_filename,
                backend_config_dict={
                    "graphs": [
                        {
                            "graph_names": graph_names,
                            # Only meaningful for a float graph; a quantized one carries its own encodings.
                            "fp16_relaxed_precision": int(not quantize and float_bitwidth == 16),
                            "vtcm_mb": vtcm_mb,
                            "O": optimization_level,
                        }
                    ],
                    "devices": [{"dsp_arch": dsp_arch, "pd_session": "unsigned"}],
                },
                generate_config=GenerateConfig(),
            )
        )

    if quantize:
        from qti.aisw.tools.core.modules.converter import QAIRTQuantizer, QuantizerInputConfig

        quantizer = QAIRTQuantizer()
        logger.warning(
            "compile: quantizing against RANDOM calibration data — the encodings are meaningless and "
            "the model will emit garbage. This measures int8 speed, nothing else."
        )

    generator = ContextBinGen()
    binaries: Dict[str, Path] = {}
    prepared: Dict[str, Path] = {}  # graph name -> the DLC that gets compiled

    for onnx_path in _subgraph_paths(subgraph_dir):
        name = onnx_path.stem
        if only is not None and name not in only:
            continue
        if resume and out_dir.joinpath(f"{name}.bin").is_file():
            binaries[name] = out_dir.joinpath(f"{name}.bin")
            continue
        dlc_path = out_dir.joinpath(f"{name}.dlc")
        input_shapes = _static_input_shapes(onnx_path, seq_len)

        convert_onnx_to_dlc(
            onnx_path,
            dlc_path,
            qnn_sdk_root=root,
            float_bitwidth=float_bitwidth,
            input_shapes=input_shapes,
        )

        compiled_dlc = dlc_path
        if quantize:
            calibration = _write_random_calibration(
                input_shapes, out_dir.joinpath(f".calibration_{name}"), calibration_samples
            )
            compiled_dlc = out_dir.joinpath(f"{name}.quantized.dlc")
            quantizer.quantize(
                QuantizerInputConfig(
                    input_dlc=str(dlc_path),
                    output_dlc=str(compiled_dlc),
                    input_list=str(calibration),
                    weights_bitwidth=weight_bitwidth,
                    act_bitwidth=act_bitwidth,
                    # Quantize the *inside* only. Left to itself the quantizer quantizes the graph
                    # boundary too, and the context binary then wants uint8 where ORT hands it the
                    # fp16 its neighbours produce:
                    #   qnn_model.cc ExecuteGraph ORT Tensor data size does not match QNN tensor data size
                    # With this the DLC keeps fp16 IO and inserts its own Convert nodes inside.
                    preserve_io_datatype="all",
                    # 4-bit only actually packs under per-row granularity. Per-tensor and
                    # per-channel emit one weight per byte, so a "W4" binary comes out the size of
                    # a W8 one — same traffic, less precision, strictly worse. And
                    # `pack_4_bit_weights=True` is a trap: it fails to compose on HTP v79 under
                    # every granularity tried. Measured on one 1.7B subgraph (fp16 = 16.84 MB):
                    #   W4 per-channel  8.53 MB    W4 per-row  4.35 MB    +pack_4_bit  compose error
                    use_per_row_quantization=per_row or weight_bitwidth == 4,
                    use_per_channel_quantization=per_channel,
                    # SYMMETRIC WEIGHTS COME FROM `per_row`, NOT FROM THIS FLAG. Measured on one
                    # subgraph, weight encoding vs compose result:
                    #   per-row  + asymmetric        sFxp_8, offset 0      -> composes  (symmetric!)
                    #   per-row  + unsignedsymmetric sFxp_8, offset 0      -> composes  (identical)
                    #   per-tensor + asymmetric      uFxp_8, offset -122   -> composes  (asymmetric)
                    #   *any granularity* + symmetric                      -> FAILS to compose
                    #                                    ("Failed to compose graphs" on HTP v79)
                    # So per-row already yields symmetric signed weights, and asking for
                    # `symmetric` outright produces a DLC the backend rejects. The default stays at
                    # QAIRT's `asymmetric` because it is the one that composes in every combination.
                    param_quantizer_schema=weight_schema,
                    act_quantizer_schema=act_schema,
                )
            )
            shutil.rmtree(calibration.parent, ignore_errors=True)

        prepared[name] = compiled_dlc
        if share_context:
            continue  # every graph goes into one binary, generated once below

        # `graph_names` has to name the graph inside the DLC, which the partitioner named after the
        # file — the HTP config is matched to graphs by name, not by position.
        output = _generate(generator, [compiled_dlc], [name], name)

        binaries[name] = Path(output.context_binary.path)
        if not keep_dlc:
            dlc_path.unlink(missing_ok=True)
            if compiled_dlc != dlc_path:
                compiled_dlc.unlink(missing_ok=True)
        logger.info(f"compile: {name} → {binaries[name].name} ({binaries[name].stat().st_size / 1e6:.1f} MB)")

    if share_context:
        # One QNN context holding all 29 graphs. The graphs and their weights are the same either
        # way — what changes is that the DSP sets a context up once instead of 29 times, which is
        # the part of the ~1.4 ms per dispatch this is meant to measure.
        names = list(prepared)
        output = _generate(generator, list(prepared.values()), names, SHARED_CONTEXT_NAME)
        shared = Path(output.context_binary.path)
        binaries = {name: shared for name in names}
        if not keep_dlc:
            for path in out_dir.glob("*.dlc"):
                path.unlink(missing_ok=True)
        logger.info(
            f"compile: {len(names)} graph(s) in one context `{shared.name}` ({shared.stat().st_size / 1e6:.1f} MB)"
        )

    logger.info(f"compile: context binaries for HTP {dsp_arch} under `{out_dir}/`")
    return binaries


def _is_query_dim(name: str | None) -> bool:
    """
    Whether a symbolic dimension is the *query* length rather than the cache length.

    `L` is what `make_dynamic_onnx` named it; `unk__{n}` is what shape inference mints downstream of
    a `GroupQueryAttention`, which it cannot see through. `L_prev` and `L_prev+1` are the KV cache,
    which stays dynamic — that axis never crosses into a context binary.
    """
    return name is not None and (name == "L" or name.startswith("unk__"))


def pin_query_length(model_ir: ir.Model, seq_len: int) -> int:
    """
    Replace the symbolic query length with `seq_len` throughout the graph (in place).

    A context binary is compiled for one shape, and ORT's QNN EP checks that before it will load
    one — a graph that still says `L` is rejected at session build:

        qnn_model.cc ParseGraphInputOrOutput Dynamic shape is not supported yet, for output: embedding

    So this is not a tidy-up, it is what makes the graph and the binaries agree. The cost is that
    the graph stops being able to read a prompt in one pass: `L` is fixed, so prefill has to be fed
    a token at a time like decode.

    Returns:
        num_pinned_dims
    """
    pinned = 0
    graph = model_ir.graph
    values = [*graph.inputs, *graph.outputs, *(out for node in graph for out in node.outputs)]
    for value in values:
        if value.shape is None:
            continue
        dims = list(value.shape)
        if not any(isinstance(d, ir.SymbolicDim) and _is_query_dim(d.value) for d in dims):
            continue
        value.shape = ir.Shape(
            [seq_len if (isinstance(d, ir.SymbolicDim) and _is_query_dim(d.value)) else d for d in dims]
        )
        pinned += 1
    return pinned


def _subgraph_io_types(subgraph_path: Path) -> Dict[str, ir.Value]:
    """
    `{value name: value}` for a subgraph's graph outputs, with types filled in.

    The Reshapes the GQA fusion introduces are created *after* the export's last shape-inference
    pass, so `q3d`/`k3d` reach the partitioner carrying neither dtype nor shape — and an `EPContext`
    node whose outputs have no type is one ONNXRuntime refuses to load:

        Node (QNNExecutionProvider__subgraph1) Op (EPContext) output arg (val_1)
        type inference failed, inferred types: index=0,tensor(uint32),tensor(int8),...

    Running inference over the extracted subgraph recovers them: it is all standard ops fed by
    typed inputs, so `val_1` comes back `FLOAT16` where the main graph could only shrug.
    """
    from onnx_ir.passes.common import ShapeInferencePass

    model = load_onnx_ir(subgraph_path)
    ShapeInferencePass(check_type=True, strict_mode=False, data_prop=False)(model)
    return {value.name: value for value in model.graph.outputs}


def attach_context_binaries(
    onnx_path: str | PathLike,
    binaries: Dict[str, Path],
    *,
    subgraph_dir: str | PathLike | None = None,
    seq_len: int = 1,
    sdk_version: str = "",
) -> Path:
    """
    Fill in the placeholder `EPContext` nodes so ORT's QNN EP loads the compiled binaries (in place).

    The partitioner left one `EPContext` node per subgraph carrying only a name and its wiring
    (`hf2mobile.exporter.onnx.partition`). This writes the attributes ORT reads:

        main_context      1   this node owns a context binary, rather than sharing an earlier one
        embed_mode        0   `ep_cache_context` is a path, not the blob inlined into the graph
        ep_cache_context      path to the `.bin`, *relative to the model* — so the export directory
                              stays movable, which matters when the whole thing is pushed to a phone
        source                what the QNN EP matches on to claim the node
        partition_name        the node's own name, echoed back

    `embed_mode=0` is deliberate: inlining ~30 binaries would put the entire model into the ONNX
    protobuf, and the 2 GB proto limit is not far away.

    When every entry of `binaries` is the same path (`share_context=True`), they are all graphs of
    one context: only the first node gets `main_context=1` and the rest `0`, and each node is
    *renamed* to its QNN graph name. With a single-graph binary the provider has only one graph to
    hand back and the node name is decoration; with several it has to pick one, and the name is what
    it picks by.
    """
    onnx_path = Path(onnx_path)
    model_ir = load_onnx_ir(onnx_path)
    shared_context = len(set(map(str, binaries.values()))) == 1 and len(binaries) > 1

    attached = 0
    for node in model_ir.graph:
        if node.op_type != EP_CONTEXT_OP or node.domain != EP_CONTEXT_DOMAIN:
            continue
        # `QNNExecutionProvider__subgraph3` -> `subgraph3`
        graph_name = (node.name or "").rsplit("__", 1)[-1]
        binary = binaries.get(graph_name)
        if binary is None:
            raise KeyError(f"{onnx_path.name}: no context binary for `{node.name}` (looked for `{graph_name}`).")

        # The context binary is the authority on what this node produces; the subgraph it was
        # compiled from is where that is written down.
        if subgraph_dir is not None:
            typed = _subgraph_io_types(Path(subgraph_dir).joinpath(f"{graph_name}.onnx"))
            for output in node.outputs:
                source = typed.get(output.name)
                if source is None:
                    continue
                if output.type is None and source.type is not None:
                    output.type = source.type
                if output.shape is None and source.shape is not None:
                    output.shape = source.shape.copy()

        if shared_context:
            node.name = graph_name  # must equal the graph's name inside the shared binary

        relative = os.path.relpath(Path(binary).resolve(), onnx_path.resolve().parent)
        node.attributes["main_context"] = ir.AttrInt64("main_context", int(attached == 0 or not shared_context))
        node.attributes["embed_mode"] = ir.AttrInt64("embed_mode", 0)
        node.attributes["ep_cache_context"] = ir.AttrString("ep_cache_context", relative)
        node.attributes["source"] = ir.AttrString("source", EP_CONTEXT_SOURCE)
        node.attributes["partition_name"] = ir.AttrString("partition_name", node.name)
        node.attributes["ep_sdk_version"] = ir.AttrString("ep_sdk_version", sdk_version)
        attached += 1

    if attached != len(binaries):
        raise RuntimeError(f"{onnx_path.name}: {attached} EPContext node(s) but {len(binaries)} context binary(ies).")

    pinned = pin_query_length(model_ir, seq_len)
    logger.info(f"compile: pinned the query length to {seq_len} on {pinned} value(s) — the graph is decode-only now")

    save_onnx_ir(model_ir, onnx_path)
    logger.info(f"compile: wired {attached} EPContext node(s) in `{onnx_path}`")
    return onnx_path


def compile_qnn_export(
    export_dir: str | PathLike,
    *,
    qnn_sdk_root: str | PathLike | None = None,
    graph_name: str = CAUSALLM_INFERENCE_GRAPH,
    **kwargs,
) -> Path:
    """
    Compile the subgraphs and wire them into `{export_dir}/{graph_name}`. Returns that graph.

    Wiring reads the context directory rather than what this call happened to build, so a run
    restricted with `only=` contributes its binaries and leaves the graph alone until the set is
    complete. That is what makes the one-process-per-subgraph loop work: the last iteration finds a
    full set and wires it, and an interrupted run resumes instead of starting over.
    """
    export_dir = Path(export_dir)
    compile_context_binaries(export_dir, qnn_sdk_root=qnn_sdk_root, **kwargs)

    context_dir = export_dir.joinpath(kwargs.get("context_dir", CONTEXT_BIN_DIR))
    shared = context_dir.joinpath(f"{SHARED_CONTEXT_NAME}.bin")
    expected = len(_subgraph_paths(export_dir.joinpath(QNN_SUBGRAPH_DIR)))
    if shared.is_file():
        binaries = {p.stem: shared for p in _subgraph_paths(export_dir.joinpath(QNN_SUBGRAPH_DIR))}
    else:
        binaries = {p.stem: p for p in context_dir.glob("subgraph*.bin")}
    if len(binaries) < expected:
        logger.info(
            f"compile: {len(binaries)}/{expected} binaries in `{context_dir}/` — "
            f"not wiring `{graph_name}` until the set is complete"
        )
        return export_dir.joinpath(graph_name)

    root = bootstrap_sdk(qnn_sdk_root)
    sdk_version = ""
    sdk_yaml = root.joinpath("sdk.yaml")
    if sdk_yaml.is_file():  # `version: 2.48.0.260626` — read without a yaml dependency
        for line in sdk_yaml.read_text().splitlines():
            if line.strip().startswith("version:"):
                sdk_version = line.split(":", 1)[1].strip()
                break

    return attach_context_binaries(
        export_dir.joinpath(graph_name),
        binaries,
        subgraph_dir=export_dir.joinpath(QNN_SUBGRAPH_DIR),
        seq_len=kwargs.get("seq_len", 1),
        sdk_version=sdk_version,
    )


def main():
    parser = argparse.ArgumentParser(
        prog="hf2mobile-compile",
        description="Compile a QNN export's subgraphs into HTP context binaries and wire them into the graph.",
    )
    parser.add_argument("export_dir", help="A QNN export directory (the one holding `subgraphs/`).")
    parser.add_argument("--qnn_sdk_root", default=None, help="Unpacked QAIRT SDK. Defaults to $QNN_SDK_ROOT.")
    parser.add_argument(
        "--dsp_arch", default="v79", help="Target HTP architecture (default: %(default)s, Snapdragon 8 Elite)."
    )
    parser.add_argument("--seq_len", type=int, default=1, help="Query length to compile for (default: %(default)s).")
    parser.add_argument(
        "--float_bitwidth", type=int, default=16, choices=(16, 32), help="Deployment precision (default: %(default)s)."
    )
    parser.add_argument("--vtcm_mb", type=int, default=8, help="HTP VTCM budget in MB (default: %(default)s).")
    parser.add_argument("--keep_dlc", action="store_true", help="Keep the intermediate `.dlc` files.")
    parser.add_argument(
        "--context_dir",
        default=CONTEXT_BIN_DIR,
        help="Subdirectory for the binaries (default: %(default)s). Give int8 and fp16 builds "
        "different ones to keep both.",
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="W8A8 the subgraph interiors. Calibration is RANDOM, so the model emits garbage — this "
        "measures int8 speed, not accuracy.",
    )
    parser.add_argument(
        "--weight_bitwidth", type=int, default=8, choices=(4, 8, 16), help="With --quantize (default: %(default)s)."
    )
    parser.add_argument(
        "--act_bitwidth", type=int, default=8, choices=(8, 16), help="With --quantize (default: %(default)s)."
    )
    parser.add_argument(
        "--per_row",
        action="store_true",
        help="Per-row weight granularity. Implied by --weight_bitwidth 4, which only packs to real "
        "4 bits under per-row; per-tensor/per-channel emit one weight per byte.",
    )
    parser.add_argument("--per_channel", action="store_true", help="Per-channel weight granularity.")
    parser.add_argument(
        "--weight_schema",
        default="asymmetric",
        choices=("symmetric", "asymmetric", "unsignedsymmetric", "signedasymmetric"),
        help="Weight quantization schema (default: %(default)s). QAIRT's own default is asymmetric.",
    )
    parser.add_argument(
        "--act_schema",
        default="asymmetric",
        choices=("symmetric", "asymmetric", "unsignedsymmetric", "signedasymmetric"),
        help="Activation quantization schema (default: %(default)s).",
    )
    parser.add_argument(
        "--share_context", action="store_true", help="Emit one QNN context holding every graph instead of one each."
    )
    parser.add_argument(
        "--graph_name",
        default=CAUSALLM_INFERENCE_GRAPH,
        help="Which graph in the export directory to wire up (default: %(default)s). Point variants "
        "at different names to keep several precisions side by side.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        metavar="NAME",
        help="Compile just these graphs (e.g. `--only subgraph12`). One process per subgraph is how "
        "you get a 37-subgraph model past the quantizer's memory growth; also resumes a failed run.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip subgraphs that already have a `.bin`. Use it on the final pass after a "
        "per-subgraph `--only` loop, so the graph gets wired without recompiling everything.",
    )
    args = parser.parse_args()

    graph = compile_qnn_export(
        args.export_dir,
        qnn_sdk_root=args.qnn_sdk_root,
        graph_name=args.graph_name,
        context_dir=args.context_dir,
        dsp_arch=args.dsp_arch,
        seq_len=args.seq_len,
        float_bitwidth=args.float_bitwidth,
        quantize=args.quantize,
        weight_bitwidth=args.weight_bitwidth,
        act_bitwidth=args.act_bitwidth,
        per_row=args.per_row,
        per_channel=args.per_channel,
        weight_schema=args.weight_schema,
        act_schema=args.act_schema,
        share_context=args.share_context,
        only=args.only,
        resume=args.resume,
        vtcm_mb=args.vtcm_mb,
        keep_dlc=args.keep_dlc,
    )
    logger.info(f"compile: done — `{graph}` is ready for the QNN execution provider")


if __name__ == "__main__":
    main()
