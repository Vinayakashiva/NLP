"""
app.py
======
Streamlit real-time dashboard for the
"Story-to-Knowledge Graph: Intelligent Event Timeline Extraction System".

Run with:
    streamlit run app.py

Lets the user paste text or upload a .txt file, runs the full extraction
pipeline live, and renders every stage (POS tags, entities, relations,
events, timeline, importance ranking, annotated text, knowledge graph)
interactively in the browser. All output files are also regenerated
in output/ and downloadable.
"""

import os
import io

import streamlit as st
import pandas as pd
import networkx as nx

from extraction import load_model, run_extraction
from timeline import build_timeline, score_events
from graph_builder import build_knowledge_graph, visualize_knowledge_graph
from pdf_loader import extract_text_from_pdf

st.set_page_config(
    page_title="Story-to-Knowledge Graph",
    page_icon="🕸️",
    layout="wide",
)

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


@st.cache_resource(show_spinner="Loading spaCy language model...")
def get_nlp():
    return load_model()


def default_text():
    if os.path.exists("input.txt"):
        with open("input.txt", "r", encoding="utf-8") as f:
            return f.read()
    return ""


# ----------------------------------------------------------------------------
# Sidebar: input controls
# ----------------------------------------------------------------------------
st.sidebar.title("🕸️ Story-to-Knowledge Graph")
st.sidebar.caption("Intelligent Event Timeline Extraction System")

input_mode = st.sidebar.radio("Input source", ["Paste text", "Upload .txt file", "Upload .pdf file", "Use input.txt"])

text = ""
if input_mode == "Paste text":
    text = st.sidebar.text_area("Paste your story / corpus", value=default_text(), height=220)
elif input_mode == "Upload .txt file":
    uploaded = st.sidebar.file_uploader("Upload a text file", type=["txt"])
    if uploaded is not None:
        text = uploaded.read().decode("utf-8")
elif input_mode == "Upload .pdf file":
    uploaded_pdf = st.sidebar.file_uploader("Upload a PDF file", type=["pdf"])
    if uploaded_pdf is not None:
        # Save to a temp path so pdfplumber (which needs a file path/stream) can read it.
        tmp_pdf_path = os.path.join(OUTPUT_DIR, "_uploaded_input.pdf")
        with open(tmp_pdf_path, "wb") as f:
            f.write(uploaded_pdf.read())
        with st.spinner("Extracting text from PDF..."):
            text = extract_text_from_pdf(tmp_pdf_path)
        if text.strip():
            st.sidebar.success(f"Extracted {len(text.split())} words from PDF.")
            with st.sidebar.expander("Preview extracted text"):
                st.text(text[:2000] + ("..." if len(text) > 2000 else ""))
        else:
            st.sidebar.error(
                "No text could be extracted (likely a scanned/image-only PDF). "
                "OCR fallback requires pytesseract + poppler installed."
            )
else:
    text = default_text()
    st.sidebar.text_area("input.txt contents", value=text, height=220, disabled=True)

run_btn = st.sidebar.button("🚀 Run Extraction Pipeline", type="primary", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Pipeline stages**\n"
    "1. POS Tagging\n"
    "2. Named Entity Recognition\n"
    "3. Relation Extraction\n"
    "4. Event Extraction\n"
    "5. Temporal Detection\n"
    "6. Temporal Ordering\n"
    "7. Knowledge Graph\n"
    "8. Importance Ranking"
)

st.title("Story-to-Knowledge Graph: Intelligent Event Timeline Extraction System")
st.caption("A real-time NLP pipeline built with spaCy, pandas, NetworkX, matplotlib, and dateparser.")

if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None

if run_btn:
    if not text.strip():
        st.error("Please provide some input text first.")
    else:
        with st.status("Running extraction pipeline...", expanded=True) as status:
            nlp = get_nlp()

            st.write("🔤 Running POS tagging + NER + dependency parsing...")
            result = run_extraction(text, nlp=nlp)

            st.write("🔗 Extracting relations and events...")
            events_scored_df = score_events(result["events_df"], result["relations_df"])

            st.write("🗓️ Ordering events chronologically...")
            timeline_df = build_timeline(events_scored_df)

            st.write("🕸️ Building knowledge graph...")
            G = build_knowledge_graph(result["relations_df"], result["entities_df"])
            graph_path = visualize_knowledge_graph(G, output_path=os.path.join(OUTPUT_DIR, "knowledge_graph.png"))

            st.write("💾 Writing output files...")
            result["entities_df"].to_csv(os.path.join(OUTPUT_DIR, "entities.csv"), index=False)
            result["relations_df"].to_csv(os.path.join(OUTPUT_DIR, "relations.csv"), index=False)
            events_scored_df.to_csv(os.path.join(OUTPUT_DIR, "events.csv"), index=False)
            timeline_df.to_csv(os.path.join(OUTPUT_DIR, "timeline.csv"), index=False)
            result["pos_df"].to_csv(os.path.join(OUTPUT_DIR, "pos_tags.csv"), index=False)
            with open(os.path.join(OUTPUT_DIR, "annotated_text.txt"), "w", encoding="utf-8") as f:
                f.write(result["annotated_text"])

            status.update(label="Pipeline complete ✅", state="complete", expanded=False)

        st.session_state.pipeline_result = {
            "pos_df": result["pos_df"],
            "entities_df": result["entities_df"],
            "relations_df": result["relations_df"],
            "events_df": events_scored_df,
            "timeline_df": timeline_df,
            "annotated_text": result["annotated_text"],
            "graph": G,
            "graph_path": graph_path,
        }

res = st.session_state.pipeline_result

if res is None:
    st.info("👈 Paste or upload text in the sidebar, then click **Run Extraction Pipeline** to begin.")
    st.stop()

# ----------------------------------------------------------------------------
# Top-level metrics
# ----------------------------------------------------------------------------
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Tokens (POS)", len(res["pos_df"]))
m2.metric("Entities", len(res["entities_df"]))
m3.metric("Relations", len(res["relations_df"]))
m4.metric("Events", len(res["events_df"]))
m5.metric("Graph Nodes / Edges", f"{res['graph'].number_of_nodes()} / {res['graph'].number_of_edges()}")

tabs = st.tabs([
    "📝 Annotated Text",
    "🔤 POS Tags",
    "🏷️ Entities (NER)",
    "🔗 Relations",
    "🎯 Events & Importance",
    "🗓️ Timeline",
    "🕸️ Knowledge Graph",
    "⬇️ Downloads",
])

# A/H. Annotated text
with tabs[0]:
    st.subheader("Annotated Text Output")
    st.caption("Entities are inline-tagged as [Text]LABEL, e.g. [Google]ORG acquired [Wiz]ORG on [January 5, 2025]DATE")
    st.code(res["annotated_text"], language=None)

# POS tagging
with tabs[1]:
    st.subheader("POS Tagging")
    st.caption("Word | Lemma | POS Tag table, produced via spaCy's tagger.")
    st.dataframe(res["pos_df"], use_container_width=True, height=500)

# NER
with tabs[2]:
    st.subheader("Named Entity Recognition")
    label_options = sorted(res["entities_df"]["Label"].unique()) if not res["entities_df"].empty else []
    selected_labels = st.multiselect("Filter by entity type", label_options, default=label_options)
    filtered = res["entities_df"][res["entities_df"]["Label"].isin(selected_labels)] if label_options else res["entities_df"]
    st.dataframe(filtered, use_container_width=True, height=420)

    if not res["entities_df"].empty:
        st.bar_chart(res["entities_df"]["Label"].value_counts())

# Relations
with tabs[3]:
    st.subheader("Relation Extraction (Subject–Verb–Object)")
    st.caption("Extracted via spaCy dependency parsing (nsubj / dobj / prep-pobj patterns).")
    st.dataframe(res["relations_df"], use_container_width=True, height=500)

# Events + Importance
with tabs[4]:
    st.subheader("Event Extraction & Importance Ranking")
    st.caption("Importance Score = Entity_Count + Relation_Count + Date_Bonus")
    st.dataframe(
        res["events_df"][["Rank", "Event_ID", "Trigger", "Actor", "Object", "Date",
                           "Entity_Count", "Relation_Count", "Date_Bonus", "Importance_Score"]],
        use_container_width=True, height=450
    )
    if not res["events_df"].empty:
        st.bar_chart(res["events_df"].set_index("Trigger")["Importance_Score"])

# Timeline
with tabs[5]:
    st.subheader("Temporal Ordering of Events")
    st.caption("Events sorted chronologically by normalized date.")
    st.dataframe(
        res["timeline_df"][["Timeline_Order", "Trigger", "Actor", "Object", "Date",
                             "Normalized_Date", "Importance_Score"]],
        use_container_width=True, height=450
    )

    dated = res["timeline_df"].dropna(subset=["Normalized_Date"])
    if not dated.empty:
        st.write("**Timeline view**")
        for _, row in dated.iterrows():
            st.markdown(
                f"- **{row['Normalized_Date']}** — *{row['Actor']}* **{row['Trigger']}** {row['Object']}"
            )

# Knowledge Graph
with tabs[6]:
    st.subheader("Knowledge Graph")
    st.caption("Nodes = entities / subjects / objects · Edges = extracted relations")
    if os.path.exists(res["graph_path"]):
        st.image(res["graph_path"], use_container_width=True)
    st.write(f"Graph density: {nx.density(res['graph']):.4f}" if res["graph"].number_of_nodes() > 1 else "")

# Downloads
with tabs[7]:
    st.subheader("Download Output Files")
    files = {
        "entities.csv": res["entities_df"].to_csv(index=False).encode("utf-8"),
        "relations.csv": res["relations_df"].to_csv(index=False).encode("utf-8"),
        "events.csv": res["events_df"].to_csv(index=False).encode("utf-8"),
        "timeline.csv": res["timeline_df"].to_csv(index=False).encode("utf-8"),
        "pos_tags.csv": res["pos_df"].to_csv(index=False).encode("utf-8"),
        "annotated_text.txt": res["annotated_text"].encode("utf-8"),
    }
    cols = st.columns(3)
    for i, (fname, data) in enumerate(files.items()):
        with cols[i % 3]:
            st.download_button(f"⬇️ {fname}", data=data, file_name=fname, use_container_width=True)

    if os.path.exists(res["graph_path"]):
        with open(res["graph_path"], "rb") as f:
            st.download_button("⬇️ knowledge_graph.png", data=f.read(),
                                file_name="knowledge_graph.png", use_container_width=True)
