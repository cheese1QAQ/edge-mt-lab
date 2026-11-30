"""Unit tests for the extensible Edge-MT-Lab knowledge graph and HTML builder."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from edge_mt_lab.cli import main
from edge_mt_lab.kb import (
    KnowledgeBaseError,
    build_knowledge_base,
    default_kb_dir,
    load_and_compile_kb,
)


def _copy_minimal_ontology(dst_kb: Path) -> None:
    dst_kb.mkdir(parents=True, exist_ok=True)
    shutil.copy(default_kb_dir() / "ontology.yaml", dst_kb / "ontology.yaml")
    (dst_kb / "concepts").mkdir(exist_ok=True)
    (dst_kb / "papers").mkdir(exist_ok=True)


def test_repo_knowledge_base_compiles_and_dist_is_synced() -> None:
    kb_dir = default_kb_dir()
    compiled = load_and_compile_kb(kb_dir)

    assert compiled.stats.paper_count >= 1
    assert compiled.stats.node_count >= 25
    assert compiled.stats.edge_count >= 40
    assert compiled.stats.benchmark_count >= 20
    assert compiled.stats.blindspot_count >= 15
    assert any(p.id == "arxiv:2308.07633" for p in compiled.papers)

    # Verify committed dist/ artifacts stay strictly synchronized with YAML sources
    dist_json = kb_dir / "dist" / "knowledge-graph.json"
    dist_html = kb_dir / "dist" / "index.html"
    assert dist_json.exists(), "Run `make kb` to generate knowledge_base/dist/knowledge-graph.json"
    assert dist_html.exists(), "Run `make kb` to generate knowledge_base/dist/index.html"

    committed_payload = json.loads(dist_json.read_text(encoding="utf-8"))
    assert committed_payload == compiled.model_dump(mode="json")
    html_text = dist_html.read_text(encoding="utf-8")
    assert "/*__KB_DATA_PLACEHOLDER__*/" not in html_text
    assert "arxiv:2308.07633" in html_text


def test_cross_paper_node_merge_and_deduplication(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb"
    _copy_minimal_ontology(kb_dir)

    (kb_dir / "concepts" / "base.yaml").write_text(
        """
nodes:
  - id: bottleneck:outliers
    title: Activation Outliers
    type: bottleneck
    domain: fundamentals
    summary: Extreme activation channels hurt quantization.
    tags: [blindspot]
    blindspot_rank: 5
edges: []
""",
        encoding="utf-8",
    )

    (kb_dir / "papers" / "00-survey.yaml").write_text(
        """
paper:
  id: "arxiv:2308.07633"
  module: 0
  short_name: "Survey"
  title: "Compression Survey"
  year: 2024
  one_liner: "Survey overview."
nodes:
  - id: method:smoothquant
    title: SmoothQuant
    type: method
    domain: quantization
    summary: Migrates quantization difficulty from activations to weights.
    key_details: ["W8A8 lossless"]
    tags: [tuning_free]
edges:
  - source: method:smoothquant
    target: bottleneck:outliers
    relation: solves
    label: "Smooths channel outliers"
""",
        encoding="utf-8",
    )

    (kb_dir / "papers" / "02-smoothquant.yaml").write_text(
        """
paper:
  id: "arxiv:2211.10438"
  module: 2
  short_name: "SmoothQuant"
  title: "SmoothQuant: Accurate and Efficient PTQ"
  year: 2023
  one_liner: "Original SmoothQuant paper."
nodes:
  - id: method:smoothquant
    title: "SmoothQuant (ICML 2023)"
    type: method
    domain: quantization
    summary: Uses alpha=0.5 migration factor per channel.
    key_details: ["W8A8 lossless", "s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)"]
    tags: [core]
edges:
  - source: method:smoothquant
    target: bottleneck:outliers
    relation: solves
    label: "Per-channel equivalent scaling eliminates activation outliers"
benchmarks:
  - method_id: method:smoothquant
    method_name: SmoothQuant
    category: W-A PTQ
    base_model: OPT-175B
    config: W8A8
    compression_or_bits: W8A8
    metric_delta: "+0.18"
    speedup: "1.56x"
""",
        encoding="utf-8",
    )

    compiled, json_path, html_path = build_knowledge_base(kb_dir, out_dir=tmp_path / "dist")
    assert json_path.exists()
    assert html_path.exists()
    assert compiled.stats.paper_count == 2

    sq = next(n for n in compiled.nodes if n.id == "method:smoothquant")
    assert sq.source_papers == ["arxiv:2308.07633", "arxiv:2211.10438"]
    assert len(sq.key_details) == 2
    assert set(sq.tags) == {"tuning_free", "core"}
    assert "alpha=0.5" in sq.summary

    # Auto-created paper nodes exist for both papers
    node_ids = {n.id for n in compiled.nodes}
    assert "paper:arxiv-2308-07633" in node_ids
    assert "paper:arxiv-2211-10438" in node_ids

    # Duplicate edge merged cleanly
    solves_edges = [
        e
        for e in compiled.edges
        if e.source == "method:smoothquant" and e.target == "bottleneck:outliers"
    ]
    assert len(solves_edges) == 1
    assert solves_edges[0].source_papers == ["arxiv:2308.07633", "arxiv:2211.10438"]


def test_dangling_edge_and_type_conflict_raise_error(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb_bad"
    _copy_minimal_ontology(kb_dir)

    (kb_dir / "papers" / "01-bad.yaml").write_text(
        """
paper:
  id: "arxiv:0000.00001"
  module: 1
  short_name: "BadPaper"
  title: "Bad Paper"
  year: 2025
nodes:
  - id: method:foo
    title: Foo
    type: method
    domain: quantization
    summary: Foo method.
edges:
  - source: method:foo
    target: method:missing-node
    relation: solves
""",
        encoding="utf-8",
    )
    with pytest.raises(KnowledgeBaseError, match="Dangling edge target"):
        load_and_compile_kb(kb_dir)

    # Now test conflicting type for the same id
    (kb_dir / "papers" / "01-bad.yaml").write_text(
        """
paper:
  id: "arxiv:0000.00001"
  module: 1
  short_name: "BadPaper"
  title: "Bad Paper"
  year: 2025
nodes:
  - id: method:foo
    title: Foo
    type: method
    domain: quantization
    summary: Foo method.
  - id: method:foo
    title: Foo Conflict
    type: bottleneck
    domain: quantization
    summary: Conflicting node type.
edges: []
""",
        encoding="utf-8",
    )
    with pytest.raises(KnowledgeBaseError, match="conflicting type"):
        load_and_compile_kb(kb_dir)


def test_cli_kb_validate_and_build(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "dist"
    assert main(["kb", "validate"]) == 0
    assert "Status     : OK" in capsys.readouterr().out

    assert main(["kb", "build", "--out-dir", str(out_dir)]) == 0
    out = capsys.readouterr().out
    assert "Edge-MT-Lab Knowledge Base Built" in out
    assert (out_dir / "knowledge-graph.json").exists()
    assert (out_dir / "index.html").exists()
