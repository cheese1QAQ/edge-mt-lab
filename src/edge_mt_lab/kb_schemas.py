"""Structured Pydantic schemas for the extensible Edge-MT-Lab knowledge graph."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

NodeType = Literal[
    "paper",
    "bottleneck",
    "paradigm",
    "method",
    "metric",
    "insight",
    "challenge",
    "qa",
]

RelationType = Literal[
    "covers",
    "sub_category_of",
    "solves",
    "mitigates",
    "combines_with",
    "evaluates_with",
    "inspires",
    "tradeoff_with",
]

DomainId = Literal[
    "fundamentals",
    "evaluation",
    "quantization",
    "pruning",
    "distillation",
    "low_rank",
    "architecture_ext",
    "future",
    "cross_domain",
]

PaperStatus = Literal["read", "reading", "queued"]


class OntologyTypeSpec(BaseModel):
    """Display and semantic specification for a knowledge graph node type."""

    id: NodeType
    label: str = Field(min_length=1)
    description: str = Field(min_length=1)
    color_light: str = Field(min_length=4)
    color_dark: str = Field(min_length=4)
    icon: str = Field(min_length=1)


class OntologyRelationSpec(BaseModel):
    """Semantic definition for an edge relation type."""

    id: RelationType
    label: str = Field(min_length=1)
    description: str = Field(min_length=1)


class OntologyDomainSpec(BaseModel):
    """Domain grouping metadata used for clustered visualization and filtering."""

    id: DomainId
    label: str = Field(min_length=1)
    description: str = Field(min_length=1)
    color_light: str = Field(min_length=4)
    color_dark: str = Field(min_length=4)
    order: int = Field(ge=1)


class KBOntology(BaseModel):
    """Canonical ontology loaded from knowledge_base/ontology.yaml."""

    node_types: list[OntologyTypeSpec] = Field(min_length=1)
    relation_types: list[OntologyRelationSpec] = Field(min_length=1)
    domains: list[OntologyDomainSpec] = Field(min_length=1)


class PaperMeta(BaseModel):
    """Metadata describing an ingested research paper or survey."""

    id: str = Field(min_length=2)
    module: int = Field(ge=0, le=9)
    short_name: str = Field(min_length=1)
    title: str = Field(min_length=1)
    authors: list[str] = Field(default_factory=list)
    year: int = Field(ge=2010, le=2035)
    venue: str = ""
    url: str = ""
    note_path: str = ""
    status: PaperStatus = "read"
    one_liner: str = ""
    takeaways: list[str] = Field(default_factory=list)


class KBNode(BaseModel):
    """Single knowledge entity in the unified knowledge graph."""

    id: str = Field(min_length=2)
    title: str = Field(min_length=1)
    short_label: str = ""
    type: NodeType
    domain: DomainId
    summary: str = Field(min_length=1)
    plain_explanation: str = ""
    analogy: str = ""
    key_details: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    blindspot_rank: int | None = Field(default=None, ge=1)
    source_papers: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)


class KBEdge(BaseModel):
    """Directed semantic relationship connecting two knowledge graph nodes."""

    source: str = Field(min_length=2)
    target: str = Field(min_length=2)
    relation: RelationType
    label: str = ""
    source_papers: list[str] = Field(default_factory=list)


class BenchmarkRecord(BaseModel):
    """Structured empirical result linked to a method node and source paper."""

    method_id: str = Field(min_length=2)
    method_name: str = Field(min_length=1)
    category: str = Field(min_length=1)
    base_model: str = Field(min_length=1)
    config: str = Field(min_length=1)
    compression_or_bits: str = Field(min_length=1)
    metric_delta: str = Field(min_length=1)
    speedup: str = "-"
    source_paper: str = ""
    notes: str = ""


class ConceptFile(BaseModel):
    """YAML document defining shared cross-paper concepts and relationships."""

    nodes: list[KBNode] = Field(default_factory=list)
    edges: list[KBEdge] = Field(default_factory=list)


class PaperKnowledgeFile(BaseModel):
    """YAML document defining knowledge extracted from a single paper."""

    paper: PaperMeta
    nodes: list[KBNode] = Field(default_factory=list)
    edges: list[KBEdge] = Field(default_factory=list)
    benchmarks: list[BenchmarkRecord] = Field(default_factory=list)


class KBStats(BaseModel):
    """Aggregate metrics for the compiled knowledge base."""

    paper_count: int
    node_count: int
    edge_count: int
    benchmark_count: int
    blindspot_count: int
    nodes_by_type: dict[str, int]
    nodes_by_domain: dict[str, int]


class CompiledKnowledgeBase(BaseModel):
    """Merged, validated knowledge graph artifact consumed by the HTML viewer."""

    schema_version: str = "1.0"
    title: str = "Edge-MT-Lab 可视化研究知识图谱与知识库"
    description: str = (
        "面向低显存（2~4 GB）大模型轻量化与机器翻译研究的统一可扩展知识库，"
        "支持按论文增量入库、自动去重合并与离线多视图交互可视化。"
    )
    ontology: KBOntology
    papers: list[PaperMeta]
    nodes: list[KBNode]
    edges: list[KBEdge]
    benchmarks: list[BenchmarkRecord]
    stats: KBStats
