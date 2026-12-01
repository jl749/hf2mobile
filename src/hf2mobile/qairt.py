"""
`qairt-converter` without the CLI: ONNX -> DLC in this interpreter, on this `.venv`.

`$QNN_SDK_ROOT/bin/x86_64-linux-clang/qairt-converter` is a plain Python script, and the work it
does is eight calls long. Everything else in it is argument plumbing. Reproducing those eight calls
here buys one thing: the conversion runs under whatever `numpy`/`onnx` the project already has,
instead of the SDK's pinned `numpy==1.26.4` in a second virtualenv.

    frontend.convert()      ONNX  -> Python IR graph
    optimizer.optimize()    IR    -> optimized IR
    backend.save()          IR    -> .dlc   (initialize + serialize + finish)

Arguments are *not* hand-rolled. `_converter_argv_parser()` rebuilds the exact parser the CLI builds
and parses a synthetic argv, so every default comes from the SDK itself and an SDK upgrade that adds
a flag cannot leave us with a half-populated namespace. `convert_args_v2_to_v1` is the SDK's own
translation from the public flag names to the internal ones the pipeline reads.

Environment: none. `bootstrap_sdk(qnn_sdk_root)` does at runtime what a shell hook would have done
at startup, so the SDK needs no `PYTHONPATH`, no `LD_LIBRARY_PATH` and no wrapper shell — pass the
SDK path to `convert_onnx_to_dlc` and call it from any interpreter.

The `LD_LIBRARY_PATH` half of that is not something `os.environ` can fix: glibc reads the search
path once, at process start, so assigning it from Python has no effect on later `dlopen`s. What does
work is loading the dependencies *first*, by absolute path, with `RTLD_GLOBAL` — a shared object is
registered under its SONAME, so when the SDK's extension is loaded its `NEEDED libc++.so.1` resolves
against the copy already in the process instead of being searched for. See `_preload_native_runtime`.

The native modules (`libPyIrGraph312.so` and friends) are clang builds needing `libc++.so.1`, LLVM's
`libunwind.so.1` and `libpython3.12.so.1.0`. They are pybind11 extensions, so despite the SDK
pinning `numpy==1.26.4` they load fine against numpy 2.x.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import os
import sys
import sysconfig
from os import PathLike
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

from .utils.logger import logger

__all__ = ["bootstrap_sdk", "convert_onnx_to_dlc", "convert_subgraphs", "preload_backend_library", "HOST_ARCH"]

HOST_ARCH = "x86_64-linux-clang"  # the SDK's own name for this host's lib/ and bin/ directories

# Dependency order — each is loaded before whatever needs it, so the loader never has to search.
_NATIVE_SONAMES = ("libunwind.so.1", "libc++abi.so.1", "libc++.so.1")

_bootstrapped: Path | None = None


# ===================== SHIMS: SDK 2.48 against this `.venv`'s package versions ===================== #


def _shim_onnx_version() -> None:
    """
    Make `onnx.version` resolvable again.

    `onnx_model_api.py` reads `onnx.version.version`. onnx stopped importing that submodule from
    `onnx/__init__.py` (1.20+), so the attribute is missing until something imports it by name — the
    submodule itself is still there, only deprecated. Importing it binds it back onto the package.
    """
    import onnx.version  # noqa: F401  (import for the side effect of binding `onnx.version`)


# ===================== BOOTSTRAP: what a shell hook would have done ===================== #


def _find_soname(soname: str, search_dirs: Sequence[Path]) -> Path | None:
    """
    Where `soname` actually is, for a loader that will not go looking.

    `ctypes.util.find_library` is no help: it shells out to `ldconfig`/`gcc`, neither of which knows
    about a Nix store or an unpacked SDK.
    """
    for directory in search_dirs:
        candidate = Path(directory, soname)
        if candidate.is_file():
            return candidate
    # NixOS keeps no global lib directory, so the store is the only place left to look. Highest
    # version wins — the sort is over `{hash}-{pname}-{version}` paths, so it is a tiebreak between
    # copies of the same library, not a choice between different ones.
    store_hits = sorted(glob.glob(f"/nix/store/*/lib/{soname}"))
    return Path(store_hits[-1]) if store_hits else None


def _preload_native_runtime(search_dirs: Sequence[Path]) -> List[Path]:
    """
    Pull the SDK extensions' shared-library dependencies into the process, ahead of the SDK.

    Loading with `RTLD_GLOBAL` registers each object under its SONAME in the global namespace, which
    is what a later `NEEDED libc++.so.1` binds against. Without this the extension import dies with
    `ImportError: libc++.so.1: cannot open shared object file` on any host that does not carry LLVM's
    runtime on the default loader path — which is every NixOS host, and most non-clang distros.

    Returns:
        the directories things were actually loaded from, for the caller to hand to child processes.
        A library that loaded by bare SONAME contributes nothing: it was already reachable, so a
        child started from this environment will reach it the same way.
    """
    # libpython needs no searching: the running interpreter already knows where its own is.
    resolved: List[Path] = []
    libpython = Path(sysconfig.get_config_var("LIBDIR") or "", sysconfig.get_config_var("LDLIBRARY") or "")
    if libpython.is_file():
        ctypes.CDLL(str(libpython), mode=ctypes.RTLD_GLOBAL)
        resolved.append(libpython.parent)

    for soname in _NATIVE_SONAMES:
        try:
            ctypes.CDLL(soname, mode=ctypes.RTLD_GLOBAL)  # already on the loader path — nothing to do
            continue
        except OSError:
            pass
        found = _find_soname(soname, search_dirs)
        if found is None:
            raise RuntimeError(
                f"`{soname}` not found. The QAIRT Python extensions are clang builds and need LLVM's "
                f"runtime ({', '.join(_NATIVE_SONAMES)}); note that a distro `libunwind` package is "
                "usually the nongnu one, which ships `libunwind.so.8` and does not satisfy this. "
                "Pass `native_lib_dirs=[...]` with the directory holding it."
            )
        logger.debug(f"qairt: preloading {found}")
        ctypes.CDLL(str(found), mode=ctypes.RTLD_GLOBAL)
        resolved.append(found.parent)

    return list(dict.fromkeys(resolved))  # de-duplicated, order kept


def _prepend_ld_library_path(directories: Sequence[Path]) -> None:
    """
    Put `directories` on `$LD_LIBRARY_PATH` — for the SDK's *child* processes, not for this one.

    Our own loader read that variable before Python started and will never read it again, which is
    what `_preload_native_runtime` exists to work around. But `framework_utils.spawn_process_and_exec`
    runs the ORT optimizer and the ONNX simplifier in a `multiprocessing` context with start method
    `"spawn"` — a brand new interpreter. `multiprocessing` hands that child the parent's `sys.path`,
    so it finds `qti.aisw` on its own; what it cannot inherit is a loaded `libc++.so.1`. Without
    this the child dies on import, the SDK logs `Process Failed with exception` at WARNING and
    quietly converts an unoptimized graph.
    """
    current = os.environ.get("LD_LIBRARY_PATH", "")
    have = current.split(os.pathsep) if current else []
    missing = [str(d) for d in directories if str(d) not in have]
    if missing:
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([*missing, *have]).strip(os.pathsep)


def preload_backend_library(library: str, qnn_sdk_root: str | PathLike | None = None) -> None:
    """
    Load a QNN backend library (`libQnnHtp.so`) by absolute path, ahead of the SDK asking for it.

    `native_executor` hands the *bare name* to a native `dlopen` (`PythonBackendManager.loadBackendLib`),
    which searches the loader path this process was started with — so without this, context binary
    generation fails with `Failed to load backend library: libQnnHtp.so` no matter what
    `$LD_LIBRARY_PATH` says now. Pre-loading registers it under its SONAME and that `dlopen` finds it.

    The transitive loads (`libHtpPrepare.so`, `libQnnHtpV79Stub.so`) need no help: the QNN libraries
    carry `RUNPATH=$ORIGIN`, so once one is loaded from the SDK directory its siblings resolve there.
    """
    root = bootstrap_sdk(qnn_sdk_root)
    path = root.joinpath("lib", HOST_ARCH, library)
    if not path.is_file():
        raise FileNotFoundError(f"{path} — no `{library}` for host arch `{HOST_ARCH}` in this SDK.")
    logger.debug(f"qairt: preloading backend library {path}")
    ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)


def bootstrap_sdk(
    qnn_sdk_root: str | PathLike | None = None,
    native_lib_dirs: Sequence[str | PathLike] = (),
) -> Path:
    """
    Make `qti.aisw` importable in this interpreter. Idempotent.

    Args:
        qnn_sdk_root: the unpacked SDK (the directory holding `lib/python`). Falls back to
            `$QNN_SDK_ROOT` when omitted.
        native_lib_dirs: extra directories to search for LLVM's runtime, tried before the Nix store.
            Only needed where those libraries are somewhere non-standard.
    Returns:
        the resolved SDK root.
    """
    global _bootstrapped

    given = str(qnn_sdk_root or os.environ.get("QNN_SDK_ROOT", "")).strip()
    if not given:  # `Path("")` is `Path(".")`, so this has to be caught before the Path()
        raise RuntimeError(
            "No SDK path. Pass `qnn_sdk_root=...` (e.g. `playground/qairt-2.48.0.260626`) or set $QNN_SDK_ROOT."
        )
    root = Path(given).expanduser().resolve()
    if not root.joinpath("lib", "python", "qti").is_dir():
        raise RuntimeError(f"{root} does not look like a QAIRT SDK — no `lib/python/qti` under it.")

    if _bootstrapped is not None:
        # The extensions are loaded process-wide and cannot be swapped, so a second root would
        # silently keep using the first. Say so rather than convert against the wrong SDK.
        if _bootstrapped != root:
            raise RuntimeError(f"SDK already bootstrapped from {_bootstrapped}; cannot switch to {root} in-process.")
        return root

    loaded_from = _preload_native_runtime([Path(d) for d in native_lib_dirs])
    _prepend_ld_library_path([*loaded_from, root.joinpath("lib", "x86_64-linux-clang")])

    # Some SDK modules read these directly (op package resolution, backend config lookup).
    os.environ["QNN_SDK_ROOT"] = str(root)
    os.environ.setdefault("QAIRT_SDK_ROOT", str(root))

    sdk_python = str(root.joinpath("lib", "python"))
    if sdk_python not in sys.path:
        sys.path.insert(0, sdk_python)

    _shim_onnx_version()
    _bootstrapped = root
    logger.debug(f"qairt: bootstrapped SDK from {root}")
    return root


def _converter_argv_parser():
    """
    The parser `qairt-converter` builds, rebuilt here.

    Reassembling it from the same five parents is what lets us hand the pipeline a fully defaulted
    namespace without copying ~100 defaults that only the SDK knows.
    """
    from qti.aisw.converters.common.backend_awareness import BackendInfo
    from qti.aisw.converters.common.converter_ir.op_graph_optimizations import IROptimizations
    from qti.aisw.converters.common.graph_optimizer import GraphOptimizer
    from qti.aisw.converters.common.qairt_converter_arguments import QairtConverterFrontendArgParser
    from qti.aisw.converters.common.utils.argparser_util import ArgParserWrapper, CustomHelpFormatter
    from qti.aisw.converters.qnn_backend.ir_to_dlc import DLCBackend

    return ArgParserWrapper(
        formatter_class=CustomHelpFormatter,
        conflict_handler="resolve",
        parents=[
            QairtConverterFrontendArgParser(),
            IROptimizations.ArgParserv2(),
            DLCBackend.ArgParserv2(),
            BackendInfo.ArgParser(),
            GraphOptimizer.ArgParser(),
        ],
    )


def _set_optimization_args(args: argparse.Namespace) -> None:
    """
    The ONNX branch of the CLI's `set_optimization_args`, verbatim.

    These are not argparse defaults — the CLI sets them on the namespace after parsing, so nothing
    in the SDK sets them for us and the optimizer reads them unconditionally. This is the one part
    of the tool that has to be copied rather than called.
    """
    args.expand_gru_op_structure = True
    args.unroll_gru_time_steps = True

    if not args.use_onnx_relay:
        if args.enable_Layout_Transform_v1:
            args.perform_layout_transformation = False
            args.perform_axes_to_spatial_first_order = True
        else:
            args.perform_layout_transformation = True
            args.perform_axes_to_spatial_first_order = False
        args.preprocess_roi_pool_inputs = True

    args.unroll_lstm_time_steps = True
    args.align_matmul_ranks = True
    args.handle_gather_negative_indices = True

    args.squash_box_decoder = True
    args.adjust_nms_features_dims = True
    args.extract_color_transform = True
    args.inject_cast_for_gather = True
    args.force_prune_cast_ops = False


def _build_args(
    onnx_path: Path,
    dlc_path: Path,
    input_shapes: Mapping[str, Sequence[int]] | None,
    output_names: Sequence[str] | None,
    float_bitwidth: int | None,
    backend: str | None,
    soc_model: str | None,
    extra_argv: Sequence[str],
) -> argparse.Namespace:
    """Public flag names in, the internal (v1) namespace the pipeline reads out."""
    from qti.aisw.converters.common.qairt_converter_arguments import convert_args_v2_to_v1

    argv: List[str] = ["--input_network", str(onnx_path), "--output_path", str(dlc_path)]
    for name, dims in (input_shapes or {}).items():
        argv += ["--source_model_input_shape", name, ",".join(str(int(d)) for d in dims)]
    for name in output_names or ():
        argv += ["--out_tensor_node", name]
    if float_bitwidth is not None:
        argv += ["--float_bitwidth", str(float_bitwidth)]
    if backend is not None:
        argv += ["--target_backend", backend]
    if soc_model is not None:
        argv += ["--target_soc_model", soc_model]
    argv += list(extra_argv)

    logger.debug(f"qairt: argv={argv}")
    args = convert_args_v2_to_v1(_converter_argv_parser().parse_args(argv))
    _set_optimization_args(args)
    return args


def convert_onnx_to_dlc(
    onnx_path: str | PathLike,
    dlc_path: str | PathLike | None = None,
    *,
    qnn_sdk_root: str | PathLike | None = None,
    native_lib_dirs: Sequence[str | PathLike] = (),
    input_shapes: Mapping[str, Sequence[int]] | None = None,
    output_names: Sequence[str] | None = None,
    float_bitwidth: int | None = None,
    backend: str | None = None,
    soc_model: str | None = None,
    extra_argv: Sequence[str] = (),
) -> Path:
    """
    Convert one ONNX graph to a DLC, in process.

    Args:
        onnx_path: the graph to convert. External weights (`{onnx_path}.data`) are picked up by the
            SDK's own ONNX loader, so nothing has to be inlined first.
        qnn_sdk_root: the unpacked QAIRT SDK. Bootstrapped on first use (see `bootstrap_sdk`);
            falls back to `$QNN_SDK_ROOT`.
        native_lib_dirs: passed to `bootstrap_sdk` — only needed if LLVM's runtime lives somewhere
            neither the loader nor the Nix store knows about.
        dlc_path: output. Defaults to `onnx_path` with a `.dlc` suffix.
        input_shapes: `{input_name: dims}`, pinning any dimension the graph left symbolic. A
            partitioned decode subgraph carries `[1, L, hidden]`; QNN needs a number, so pass
            `{"embedding": (1, 1, 1024)}`.
        output_names: graph outputs to keep. Optional for ONNX — the SDK reads them off the graph.
        float_bitwidth: `16` or `32`. **Not** "keep what the source model had" — the SDK defaults to
            32, so an fp16 ONNX is upcast and the DLC comes out twice the size (measured on
            `subgraph1`: 16.8 MB unset vs 8.4 MB at `float_bitwidth=16`). Pass 16 for an fp16 model.
        backend / soc_model: enable backend-aware conversion (e.g. `"HTP"`, `"SM8650"`). Without
            them the DLC is backend-agnostic.
        extra_argv: escape hatch — any other `qairt-converter` flag, passed through verbatim
            (`("--onnx_skip_simplification",)`).
    Returns:
        the written `.dlc` path.
    """
    bootstrap_sdk(qnn_sdk_root, native_lib_dirs)  # must precede every `qti.aisw` import below

    from qti.aisw.converters.common.backend_awareness import BackendInfo
    from qti.aisw.converters.common.converter_ir.op_graph_optimizations import IROptimizations
    from qti.aisw.converters.onnx.onnx_to_ir import OnnxConverterFrontend
    from qti.aisw.converters.qnn_backend.custom_ops.op_factory import QnnCustomOpFactory
    from qti.aisw.converters.qnn_backend.ir_to_dlc import DLCBackend

    onnx_path = Path(onnx_path).resolve()
    if not onnx_path.is_file():
        raise FileNotFoundError(onnx_path)
    dlc_path = Path(dlc_path).resolve() if dlc_path is not None else onnx_path.with_suffix(".dlc")
    dlc_path.parent.mkdir(parents=True, exist_ok=True)

    args = _build_args(onnx_path, dlc_path, input_shapes, output_names, float_bitwidth, backend, soc_model, extra_argv)

    # ===== the eight calls the CLI makes for a single-graph conversion ===== #
    backend_info_obj = BackendInfo.get_instance(args.backend, args.soc_model)
    frontend = OnnxConverterFrontend(
        args,
        custom_op_factory=QnnCustomOpFactory(),
        validator=None,  # `--onnx_validate_models` re-runs the model in onnxruntime; not our job here
        backend_info_obj=backend_info_obj,
    )
    ir_graph = frontend.convert()
    optimized_graph = IROptimizations(args).optimize(ir_graph, backend_info_obj)

    # `save` is `initialize` + `serialize` + `finish`; the CLI spells those out (and calls
    # `initialize` twice, harmlessly) because its multi-shape path interleaves several serializes.
    DLCBackend(args).save(optimized_graph, is_qairt=True, backend_info_obj=backend_info_obj)

    logger.info(f"qairt: {onnx_path.name} → {dlc_path}")
    return dlc_path


def convert_subgraphs(
    subgraph_dir: str | PathLike,
    dlc_dir: str | PathLike | None = None,
    *,
    seq_len: int = 1,
    qnn_sdk_root: str | PathLike | None = None,
    **kwargs,
) -> Dict[Path, Path]:
    """
    Convert every `subgraph{i}.onnx` a QNN export left behind.

    Only the partitioned subgraphs are convertible: the main graph keeps the `EPContext` and
    `GroupQueryAttention` nodes, and neither is an op the QAIRT frontend knows.

    Every symbolic dimension is pinned to `seq_len` (the decode graph only ever runs one token), so
    the caller does not have to spell out `input_shapes` per subgraph.
    """
    import onnx_ir as ir

    subgraph_dir = Path(subgraph_dir)
    dlc_dir = Path(dlc_dir) if dlc_dir is not None else subgraph_dir
    paths = sorted(subgraph_dir.glob("subgraph*.onnx"), key=lambda p: int("".join(c for c in p.stem if c.isdigit())))
    if not paths:
        raise FileNotFoundError(f"no `subgraph*.onnx` under {subgraph_dir}")

    converted: Dict[Path, Path] = {}
    for path in paths:
        graph = ir.load(path).graph
        input_shapes = {
            value.name: [seq_len if not isinstance(dim, int) else dim for dim in value.shape]
            for value in graph.inputs
            if value.shape is not None
        }
        converted[path] = convert_onnx_to_dlc(
            path,
            dlc_dir.joinpath(f"{path.stem}.dlc"),
            qnn_sdk_root=qnn_sdk_root,
            input_shapes=input_shapes,
            **kwargs,
        )
    return converted
