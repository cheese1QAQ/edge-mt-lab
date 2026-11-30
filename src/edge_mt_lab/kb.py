"""Extensible knowledge graph loader, validator, merger, and offline HTML compiler."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

from edge_mt_lab.kb_schemas import (
    BenchmarkRecord,
    CompiledKnowledgeBase,
    ConceptFile,
    KBEdge,
    KBNode,
    KBOntology,
    KBStats,
    PaperKnowledgeFile,
    PaperMeta,
)

DATA_PLACEHOLDER = "/*__KB_DATA_PLACEHOLDER__*/"


class KnowledgeBaseError(ValueError):
    """Raised when knowledge base YAML files fail schema or referential validation."""


def default_kb_dir() -> Path:
    """Return repository-root knowledge_base/ directory when run from source."""
    return Path(__file__).resolve().parents[2] / "knowledge_base"


def default_viewer_template_path() -> Path:
    """Return the packaged offline HTML viewer template path."""
    return Path(__file__).resolve().parent / "kb_viewer.html"


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise KnowledgeBaseError(f"YAML file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise KnowledgeBaseError(f"Expected a YAML mapping at root of {path}")
    return raw


def _dedupe_extend(existing: list[str], incoming: list[str]) -> list[str]:
    seen = set(existing)
    merged = list(existing)
    for item in incoming:
        if item and item not in seen:
            seen.add(item)
            merged.append(item)
    return merged


def _merge_text(existing: str, incoming: str) -> str:
    if not incoming:
        return existing
    if not existing:
        return incoming
    if incoming == existing or incoming in existing:
        return existing
    if existing in incoming:
        return incoming
    return f"{existing}\n\n{incoming}"


def _merge_nodes(existing: KBNode, incoming: KBNode, source_file: Path) -> KBNode:
    """Merge two node definitions sharing the same canonical id across multiple papers."""
    if existing.type != incoming.type:
        raise KnowledgeBaseError(
            f"Node '{existing.id}' in {source_file} has conflicting type "
            f"'{incoming.type}' (existing: '{existing.type}')"
        )
    if existing.domain != incoming.domain:
        raise KnowledgeBaseError(
            f"Node '{existing.id}' in {source_file} has conflicting domain "
            f"'{incoming.domain}' (existing: '{existing.domain}')"
        )

    merged_rank = existing.blindspot_rank
    if incoming.blindspot_rank is not None:
        merged_rank = (
            incoming.blindspot_rank
            if merged_rank is None
            else min(merged_rank, incoming.blindspot_rank)
        )

    return KBNode(
        id=existing.id,
        title=existing.title if len(existing.title) >= len(incoming.title) else incoming.title,
        short_label=existing.short_label or incoming.short_label,
        type=existing.type,
        domain=existing.domain,
        summary=_merge_text(existing.summary, incoming.summary),
        plain_explanation=_merge_text(existing.plain_explanation, incoming.plain_explanation),
        analogy=_merge_text(existing.analogy, incoming.analogy),
        key_details=_dedupe_extend(existing.key_details, incoming.key_details),
        tags=_dedupe_extend(existing.tags, incoming.tags),
        blindspot_rank=merged_rank,
        source_papers=_dedupe_extend(existing.source_papers, incoming.source_papers),
        references=_dedupe_extend(existing.references, incoming.references),
    )


def _canonical_paper_node_id(paper_id: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", paper_id.lower()).strip("-")
    return f"paper:{slug}"


def _iter_active_yaml_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix in {".yaml", ".yml"} and not p.name.startswith("_")
    )


def load_and_compile_kb(kb_dir: Path | None = None) -> CompiledKnowledgeBase:
    """Load ontology, shared concepts, and paper YAML files into a validated knowledge graph."""
    root = kb_dir or default_kb_dir()
    ontology_path = root / "ontology.yaml"
    ontology = KBOntology.model_validate(_load_yaml_mapping(ontology_path))

    valid_node_types = {spec.id for spec in ontology.node_types}
    valid_relations = {spec.id for spec in ontology.relation_types}
    domain_order = {spec.id: spec.order for spec in ontology.domains}

    nodes_by_id: dict[str, KBNode] = {}
    edges_by_key: dict[tuple[str, str, str], KBEdge] = {}
    papers_by_id: dict[str, PaperMeta] = {}
    benchmarks: list[BenchmarkRecord] = []

    def upsert_node(node: KBNode, source_file: Path, paper_id: str | None = None) -> None:
        if node.type not in valid_node_types:
            raise KnowledgeBaseError(f"Unknown node type '{node.type}' in {source_file}")
        if node.domain not in domain_order:
            raise KnowledgeBaseError(f"Unknown node domain '{node.domain}' in {source_file}")
        stamped_sources = _dedupe_extend(node.source_papers, [paper_id] if paper_id else [])
        normalized = node.model_copy(
            update={
                "short_label": node.short_label or node.title,
                "source_papers": stamped_sources,
            }
        )
        if normalized.id in nodes_by_id:
            nodes_by_id[normalized.id] = _merge_nodes(
                nodes_by_id[normalized.id], normalized, source_file
            )
        else:
            nodes_by_id[normalized.id] = normalized

    def upsert_edge(edge: KBEdge, source_file: Path, paper_id: str | None = None) -> None:
        if edge.relation not in valid_relations:
            raise KnowledgeBaseError(f"Unknown relation '{edge.relation}' in {source_file}")
        if edge.source == edge.target:
            raise KnowledgeBaseError(
                f"Self-loop edge '{edge.source}' -> '{edge.target}' in {source_file}"
            )
        stamped_sources = _dedupe_extend(edge.source_papers, [paper_id] if paper_id else [])
        normalized = edge.model_copy(update={"source_papers": stamped_sources})
        key = (normalized.source, normalized.target, normalized.relation)
        if key in edges_by_key:
            prev = edges_by_key[key]
            best_label = (
                prev.label if len(prev.label) >= len(normalized.label) else normalized.label
            )
            edges_by_key[key] = prev.model_copy(
                update={
                    "label": best_label,
                    "source_papers": _dedupe_extend(prev.source_papers, normalized.source_papers),
                }
            )
        else:
            edges_by_key[key] = normalized

    # 1. Load shared cross-paper concepts
    for concept_path in _iter_active_yaml_files(root / "concepts"):
        concept_doc = ConceptFile.model_validate(_load_yaml_mapping(concept_path))
        for node in concept_doc.nodes:
            upsert_node(node, concept_path)
        for edge in concept_doc.edges:
            upsert_edge(edge, concept_path)

    # 2. Load per-paper knowledge files
    for paper_path in _iter_active_yaml_files(root / "papers"):
        paper_doc = PaperKnowledgeFile.model_validate(_load_yaml_mapping(paper_path))
        paper = paper_doc.paper
        if paper.id in papers_by_id:
            raise KnowledgeBaseError(f"Duplicate paper id '{paper.id}' in {paper_path}")
        papers_by_id[paper.id] = paper

        # Ensure every ingested paper has a corresponding paper node in the graph
        paper_node_id = _canonical_paper_node_id(paper.id)
        has_explicit_paper_node = any(n.id == paper_node_id for n in paper_doc.nodes)
        if not has_explicit_paper_node:
            upsert_node(
                KBNode(
                    id=paper_node_id,
                    title=paper.title,
                    short_label=paper.short_name,
                    type="paper",
                    domain="fundamentals",
                    summary=paper.one_liner or paper.title,
                    key_details=list(paper.takeaways),
                    source_papers=[paper.id],
                    references=[r for r in [paper.url, paper.note_path] if r],
                ),
                paper_path,
                paper_id=paper.id,
            )

        for node in paper_doc.nodes:
            upsert_node(node, paper_path, paper_id=paper.id)
        for edge in paper_doc.edges:
            upsert_edge(edge, paper_path, paper_id=paper.id)
        for bench in paper_doc.benchmarks:
            benchmarks.append(
                bench.model_copy(update={"source_paper": bench.source_paper or paper.id})
            )

    if not nodes_by_id:
        raise KnowledgeBaseError(f"Knowledge base at {root} contains no nodes")

    # 3. Referential integrity verification
    for edge in edges_by_key.values():
        if edge.source not in nodes_by_id:
            raise KnowledgeBaseError(
                f"Dangling edge source '{edge.source}' (relation='{edge.relation}', "
                f"target='{edge.target}')"
            )
        if edge.target not in nodes_by_id:
            raise KnowledgeBaseError(
                f"Dangling edge target '{edge.target}' (relation='{edge.relation}', "
                f"source='{edge.source}')"
            )

    for bench in benchmarks:
        if bench.method_id not in nodes_by_id:
            raise KnowledgeBaseError(
                f"Benchmark '{bench.method_name}' references unknown node id '{bench.method_id}'"
            )

    # 4. Deterministic ordering for clean Git diffs
    sorted_papers = sorted(papers_by_id.values(), key=lambda p: (p.module, p.year, p.id))
    sorted_nodes = sorted(
        nodes_by_id.values(),
        key=lambda n: (domain_order[n.domain], n.type, n.blindspot_rank or 9999, n.id),
    )
    sorted_edges = sorted(
        edges_by_key.values(),
        key=lambda e: (e.source, e.relation, e.target),
    )

    nodes_by_type: dict[str, int] = {}
    nodes_by_domain: dict[str, int] = {}
    blindspot_count = 0
    for node in sorted_nodes:
        nodes_by_type[node.type] = nodes_by_type.get(node.type, 0) + 1
        nodes_by_domain[node.domain] = nodes_by_domain.get(node.domain, 0) + 1
        if node.blindspot_rank is not None:
            blindspot_count += 1

    stats = KBStats(
        paper_count=len(sorted_papers),
        node_count=len(sorted_nodes),
        edge_count=len(sorted_edges),
        benchmark_count=len(benchmarks),
        blindspot_count=blindspot_count,
        nodes_by_type=dict(sorted(nodes_by_type.items())),
        nodes_by_domain=dict(sorted(nodes_by_domain.items())),
    )

    return CompiledKnowledgeBase(
        ontology=ontology,
        papers=sorted_papers,
        nodes=sorted_nodes,
        edges=sorted_edges,
        benchmarks=benchmarks,
        stats=stats,
    )


def render_kb_html(
    compiled: CompiledKnowledgeBase,
    *,
    template_path: Path | None = None,
) -> str:
    """Inject compiled knowledge graph JSON into the standalone offline HTML viewer."""
    tpl_path = template_path or default_viewer_template_path()
    if not tpl_path.exists():
        raise KnowledgeBaseError(f"HTML viewer template not found: {tpl_path}")
    template = tpl_path.read_text(encoding="utf-8")
    if DATA_PLACEHOLDER not in template:
        raise KnowledgeBaseError(
            f"Viewer template {tpl_path} is missing placeholder '{DATA_PLACEHOLDER}'"
        )
    payload = json.dumps(
        compiled.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    safe_payload = payload.replace("</", "<\\/")
    return template.replace(DATA_PLACEHOLDER, safe_payload, 1)


def build_knowledge_base(
    kb_dir: Path | None = None,
    *,
    out_dir: Path | None = None,
    template_path: Path | None = None,
) -> tuple[CompiledKnowledgeBase, Path, Path]:
    """Validate, compile, and write dist/knowledge-graph.json and dist/index.html."""
    root = kb_dir or default_kb_dir()
    compiled = load_and_compile_kb(root)
    target_dir = out_dir or (root / "dist")
    target_dir.mkdir(parents=True, exist_ok=True)

    json_path = target_dir / "knowledge-graph.json"
    html_path = target_dir / "index.html"

    json_text = json.dumps(compiled.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
    json_path.write_text(json_text, encoding="utf-8")
    html_path.write_text(render_kb_html(compiled, template_path=template_path), encoding="utf-8")
    return compiled, json_path, html_path
