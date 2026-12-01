"""
Graph partitioning around the dynamic ops (partition_non_dynamic_subgraphs)
──────────────────────────────────────────────────────────────────────────

Everything the KV cache length reaches lives inside `GroupQueryAttention`; the rest of the graph
only ever sees `(batch, query_len, hidden)`. Cutting there leaves runs of shape-static nodes — the
norms, projections and MLPs of one decoder layer — that an NPU can take whole.

    embedding ─→ EPContext(subgraph1) ─→ GQA_0 ─→ EPContext(subgraph2) ─→ GQA_1 ─→ ... ─→ LM head
                              └───────────────── residual ─────────────────┘

Each region is written out as a standalone `subgraph{i}.onnx` carrying its own weights, and an
`EPContext` placeholder takes its place in the main graph. What is left behind is the dynamic
remainder: the attentions, the token embedding, the LM head, and one `EPContext` per subgraph.

Three nodes are boundaries rather than region members:
  * every `GroupQueryAttention` — the reason the cut exists.
  * the token embedding and the LM head — one vocab-sized weight, usually tied, that is not worth
    handing to the NPU twice.
"""

from os import PathLike
from pathlib import Path
from typing import Dict, List, Set

import onnx_ir as ir
from onnx_ir.passes.common import RemoveUnusedNodesPass

from hf2mobile.constant import LOGITS_NAME
from hf2mobile.utils.logger import logger
from hf2mobile.utils.onnx_helper import get_const_tensor, save_onnx_ir, update_opset

EP_CONTEXT_DOMAIN = "com.microsoft"
EP_CONTEXT_OP = "EPContext"
EP_CONTEXT_NAME = "QNNExecutionProvider__{subgraph}"


def _boundary_value(value: ir.Value, const: ir.TensorProtocol | None = None) -> ir.Value:
    """
    A detached twin of `value` — same name, type and shape, but no producer and no uses.

    Cutting an edge needs two endpoints: the twin takes one side of the cut and `value` keeps the
    other. They share a name, so the two graphs still read as one.
    """
    return ir.Value(
        name=value.name,
        type=value.type,
        shape=value.shape.copy() if value.shape is not None else None,
        const_value=const,
    )


def _region_stages(
    graph: ir.Graph,
    cut_index: Dict[ir.Node, int],
    entry_nodes: Set[ir.Node],
    barriers: Set[ir.Node],
) -> Dict[ir.Node, int]:
    """
    Stage number per node: how many cut nodes sit between it and the graph inputs.

    A node lands one stage past the latest of its inputs, so the residual that skips an attention
    (`Add(hidden_states, attention_out)`) is pulled forward into the stage of the cut it crossed —
    which is exactly what makes `hidden_states` an edge that has to cross the region boundary.

    Constants are stage-neutral: a weight is not what puts a node downstream of anything. Nodes that
    read nothing else (a transposed LM head weight, a shape `Constant`) come back unstaged, and the
    caller leaves those in the main graph.

    Returns nodes in graph order (`dict` keeps insertion order), so each region's node list comes
    out topologically sorted.
    """
    stages: Dict[ir.Node, int] = {}

    def _value_stage(value: ir.Value | None) -> int | None:
        if value is None or get_const_tensor(value) is not None:
            return None  # unset input / weight / Constant — rides along with whoever reads it
        producer = value.producer()
        if producer is None:
            return 0  # graph input
        if producer in cut_index:
            return cut_index[producer] + 1
        if producer in entry_nodes:
            return 0
        return stages.get(producer)  # None: the producer stayed in the main graph

    for node in graph:  # topological, so every producer is already staged by the time it is read
        if node in barriers:
            continue
        staged = [stage for stage in map(_value_stage, node.inputs) if stage is not None]
        if staged:
            stages[node] = max(staged)
    return stages


def _extract_region(
    model_ir: ir.Model,
    nodes: List[ir.Node],
    anchor: ir.Node,
    subgraph_path: Path,
) -> None:
    """
    Move `nodes` out of the main graph into `subgraph_path`, leaving an `EPContext` node behind.

    The boundary is read off the use-def links rather than declared: a value the region reads but
    does not produce is an input, a value it produces that anything outside still reads is an
    output. Weights are the exception — they are re-registered as initializers of the subgraph
    rather than becoming inputs, so each subgraph is a standalone ONNX.

    `anchor` is the node the region feeds (its `GroupQueryAttention`, or the LM head for the last
    region); the `EPContext` node takes the region's place immediately before it.
    """
    graph = model_ir.graph
    region = frozenset(nodes)

    produced = [out for node in nodes for out in node.outputs]
    produced_set = frozenset(produced)

    external: List[ir.Value] = []
    for node in nodes:
        for value in node.inputs:
            if value is not None and value not in produced_set and value not in external:
                external.append(value)
    escaping = [v for v in produced if v.is_graph_output() or any(use.node not in region for use in v.uses())]

    graph.remove(nodes, safe=False)  # detaches the nodes; every use-def link survives untouched

    # ===== inputs: the region reads the twin, the EPContext node reads the original ===== #
    sub_inputs: List[ir.Value] = []
    sub_initializers: List[ir.Value] = []
    ep_inputs: List[ir.Value] = []
    for value in external:
        const = get_const_tensor(value)
        twin = _boundary_value(value, const)
        for use in tuple(value.uses()):
            if use.node in region:
                use.node.replace_input_with(use.idx, twin)
        if const is None:
            sub_inputs.append(twin)
            ep_inputs.append(value)
        else:
            sub_initializers.append(twin)

    # ===== outputs: the region keeps the original, everything left behind reads the twin ===== #
    ep_outputs: List[ir.Value] = []
    for value in escaping:
        twin = _boundary_value(value)
        for use in tuple(value.uses()):
            if use.node not in region:
                use.node.replace_input_with(use.idx, twin)
        if value.is_graph_output():
            graph.outputs[graph.outputs.index(value)] = twin
        ep_outputs.append(twin)

    graph.insert_before(
        anchor,
        ir.Node(
            EP_CONTEXT_DOMAIN,
            EP_CONTEXT_OP,
            inputs=ep_inputs,
            outputs=ep_outputs,
            name=EP_CONTEXT_NAME.format(subgraph=subgraph_path.stem),
        ),
    )

    domains = {node.domain for node in nodes} | {""}
    save_onnx_ir(
        ir.Model(
            ir.Graph(
                sub_inputs,
                escaping,
                nodes=nodes,
                initializers=sub_initializers,
                name=subgraph_path.stem,
                opset_imports={d: v for d, v in model_ir.opset_imports.items() if d in domains},
            ),
            ir_version=model_ir.ir_version,
            producer_name=model_ir.producer_name,
        ),
        subgraph_path,
    )


def partition_non_dynamic_subgraphs(
    model_ir: ir.Model,
    subgraph_dir: str | PathLike,
    *,
    cut_domain: str = EP_CONTEXT_DOMAIN,
    cut_op_type: str = "GroupQueryAttention",
    entry_input_name: str = "input_ids",
    exit_output_name: str = LOGITS_NAME,
) -> List[Path]:
    """
    Split the main graph at every `GroupQueryAttention`, writing each piece out as its own ONNX (in-place).

    The `EPContext` nodes left behind are placeholders — name and wiring only, no `ep_cache_context`.
    Compiling a subgraph to a context binary and pointing its node at it is a later step.

    Args:
        model_ir: the GQA-fused main graph, after `optimize_onnx` (local functions must be inlined).
        subgraph_dir: directory the `subgraph{i}.onnx` files are written to (created if missing).
    Returns:
        the written subgraph paths, in execution order.
    """
    graph: ir.Graph = model_ir.graph

    cuts = [node for node in graph if node.domain == cut_domain and node.op_type == cut_op_type]
    if not cuts:
        raise RuntimeError(
            f"partition_non_dynamic_subgraphs: no `{cut_domain}.{cut_op_type}` node to cut at — the graph "
            "has to be fused (`fuse_group_query_attention`) before it can be partitioned."
        )

    entry_value = next((v for v in graph.inputs if v.name == entry_input_name), None)
    if entry_value is None:
        raise RuntimeError(f"partition_non_dynamic_subgraphs: no graph input named `{entry_input_name}`.")
    entry_nodes = set(entry_value.consumers())

    exit_value = next((v for v in graph.outputs if v.name == exit_output_name), None)
    if exit_value is None or exit_value.producer() is None:
        raise RuntimeError(f"partition_non_dynamic_subgraphs: no graph output named `{exit_output_name}` to cut at.")
    exit_node = exit_value.producer()

    cut_index = {node: i for i, node in enumerate(cuts)}
    stages = _region_stages(graph, cut_index, entry_nodes, barriers=set(cuts) | entry_nodes | {exit_node})

    regions: List[List[ir.Node]] = [[] for _ in range(len(cuts) + 1)]
    for node, stage in stages.items():
        regions[stage].append(node)

    subgraph_dir = Path(subgraph_dir)
    subgraph_dir.mkdir(parents=True, exist_ok=True)

    saved: List[Path] = []
    for i, region in enumerate(regions):
        if not region:  # nothing between two cuts: no subgraph, and nothing to leave an EPContext for
            continue
        subgraph_path = subgraph_dir.joinpath(f"subgraph{i + 1}.onnx")
        _extract_region(model_ir, region, anchor=cuts[i] if i < len(cuts) else exit_node, subgraph_path=subgraph_path)
        saved.append(subgraph_path)

    update_opset(model_ir, domain=EP_CONTEXT_DOMAIN, version=1)
    RemoveUnusedNodesPass()(model_ir)  # the weights left with their regions; drop what nothing reads anymore
    graph.sort()  # EPContext nodes took the place of whole regions — restore topological order
    logger.debug(f"partition_non_dynamic_subgraphs: extracted {len(saved)} subgraph(s) at {len(cuts)} cut(s)")
    return saved


__all__ = ["partition_non_dynamic_subgraphs"]
