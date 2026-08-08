"""
graph_builder.py
=================
G. Knowledge Graph Construction

Builds a directed NetworkX graph where:
  - Nodes  = Entities / subjects / objects appearing in extracted relations
  - Edges  = Relations (predicate as edge label)

Also renders the graph to a PNG via matplotlib.
"""

import networkx as nx
import matplotlib
matplotlib.use("Agg")  # headless backend, safe for scripts/servers
import matplotlib.pyplot as plt
import pandas as pd


def build_knowledge_graph(relations_df: pd.DataFrame, entities_df: pd.DataFrame = None) -> nx.DiGraph:
    """
    Construct a directed graph from Subject -> Object edges labeled by Predicate.
    Optionally annotate node types using the entities table (best-effort match).
    """
    G = nx.DiGraph()

    # Best-effort entity-type lookup so nodes can be colored by type later.
    label_lookup = {}
    if entities_df is not None and not entities_df.empty:
        for _, row in entities_df.iterrows():
            label_lookup[row["Text"]] = row["Label"]

    for _, row in relations_df.iterrows():
        subj, pred, obj = row["Subject"], row["Predicate"], row["Object"]
        if not subj:
            continue
        G.add_node(subj, label=label_lookup.get(subj, "OTHER"))
        if obj:
            G.add_node(obj, label=label_lookup.get(obj, "OTHER"))
            G.add_edge(subj, obj, relation=pred)

    return G


NODE_COLOR_MAP = {
    "PERSON": "#F4A261",
    "ORG": "#2A9D8F",
    "GPE": "#E76F51",
    "DATE": "#8ECAE6",
    "EVENT": "#9B5DE5",
    "PRODUCT": "#F15BB5",
    "MONEY": "#43AA8B",
    "OTHER": "#B0B0B0",
}


def visualize_knowledge_graph(G: nx.DiGraph, output_path: str = "output/knowledge_graph.png"):
    """Render the knowledge graph to a PNG file using matplotlib + NetworkX."""
    if G.number_of_nodes() == 0:
        # still produce an empty placeholder image so downstream steps don't fail
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No graph data available", ha="center", va="center")
        ax.axis("off")
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path

    plt.figure(figsize=(16, 11))
    pos = nx.spring_layout(G, k=0.9, seed=42, iterations=50)

    node_colors = [NODE_COLOR_MAP.get(G.nodes[n].get("label", "OTHER"), "#B0B0B0") for n in G.nodes]

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=1600, alpha=0.9)
    nx.draw_networkx_labels(G, pos, font_size=8, font_weight="bold")
    nx.draw_networkx_edges(G, pos, arrowstyle="-|>", arrowsize=18, edge_color="#555555",
                            connectionstyle="arc3,rad=0.08")

    edge_labels = nx.get_edge_attributes(G, "relation")
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7,
                                  font_color="#333333", label_pos=0.5)

    plt.title("Story-to-Knowledge Graph: Extracted Entity-Relation Network", fontsize=14)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return output_path
