"""
main.py
=======
Story-to-Knowledge Graph: Intelligent Event Timeline Extraction System
------------------------------------------------------------------------
Command-line entry point. Reads a text corpus, runs the full extraction
pipeline (POS -> NER -> Relations -> Events -> Temporal -> Timeline ->
Importance -> Knowledge Graph), and writes all required output files.

Usage:
    python main.py                     # uses input.txt, writes to output/
    python main.py --input mytext.txt --outdir results
"""

import argparse
import os

from extraction import load_model, run_extraction
from timeline import build_timeline, score_events
from graph_builder import build_knowledge_graph, visualize_knowledge_graph
from pdf_loader import load_corpus


def run_pipeline(input_path: str, outdir: str = "output", verbose: bool = True):
    os.makedirs(outdir, exist_ok=True)

    # Accepts either a .txt file or a .pdf file transparently.
    text = load_corpus(input_path)
    if not text.strip():
        raise ValueError(
            f"No extractable text found in '{input_path}'. "
            "If this is a scanned PDF, OCR dependencies (pytesseract, pdf2image, poppler) may be missing."
        )

    if verbose:
        print(f"[1/8] Loading spaCy model and processing text from '{input_path}' ...")
    nlp = load_model()
    result = run_extraction(text, nlp=nlp)

    pos_df = result["pos_df"]
    entities_df = result["entities_df"]
    relations_df = result["relations_df"]
    events_df = result["events_df"]
    temporal_df = result["temporal_df"]
    annotated_text = result["annotated_text"]

    if verbose:
        print(f"[2/8] POS tagging complete: {len(pos_df)} tokens tagged.")
        print(f"[3/8] NER complete: {len(entities_df)} entities extracted.")
        print(f"[4/8] Relation extraction complete: {len(relations_df)} SVO triples found.")
        print(f"[5/8] Event extraction complete: {len(events_df)} events identified.")

    # F. Event importance scoring
    events_scored_df = score_events(events_df, relations_df)
    if verbose:
        print(f"[6/8] Importance scoring complete.")

    # E. Temporal ordering
    timeline_df = build_timeline(events_scored_df)
    if verbose:
        print(f"[7/8] Timeline built with {len(timeline_df)} ordered events.")

    # G. Knowledge graph
    G = build_knowledge_graph(relations_df, entities_df)
    graph_path = visualize_knowledge_graph(G, output_path=os.path.join(outdir, "knowledge_graph.png"))
    if verbose:
        print(f"[8/8] Knowledge graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges -> {graph_path}")

    # --- Write all output files -------------------------------------------------
    entities_df.to_csv(os.path.join(outdir, "entities.csv"), index=False)
    relations_df.to_csv(os.path.join(outdir, "relations.csv"), index=False)
    events_scored_df.to_csv(os.path.join(outdir, "events.csv"), index=False)
    timeline_df.to_csv(os.path.join(outdir, "timeline.csv"), index=False)
    pos_df.to_csv(os.path.join(outdir, "pos_tags.csv"), index=False)

    with open(os.path.join(outdir, "annotated_text.txt"), "w", encoding="utf-8") as f:
        f.write(annotated_text)

    if verbose:
        print("\nAll outputs written to:", os.path.abspath(outdir))
        for fname in ["entities.csv", "relations.csv", "events.csv", "timeline.csv",
                      "pos_tags.csv", "annotated_text.txt", "knowledge_graph.png"]:
            print("  -", os.path.join(outdir, fname))

    return {
        "pos_df": pos_df,
        "entities_df": entities_df,
        "relations_df": relations_df,
        "events_df": events_scored_df,
        "timeline_df": timeline_df,
        "annotated_text": annotated_text,
        "graph": G,
        "graph_path": graph_path,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Story-to-Knowledge Graph: Intelligent Event Timeline Extraction System"
    )
    parser.add_argument("--input", default="input.txt", help="Path to input text corpus")
    parser.add_argument("--outdir", default="output", help="Directory to write output files")
    args = parser.parse_args()

    run_pipeline(args.input, args.outdir)


if __name__ == "__main__":
    main()
