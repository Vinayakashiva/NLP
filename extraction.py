"""
extraction.py
=============
Core NLP extraction module for the Story-to-Knowledge Graph pipeline.

Responsibilities:
  1. POS Tagging               -> pos_tagging()
  2. Named Entity Recognition  -> extract_entities()
  3. Relation Extraction (SVO) -> extract_relations()
  4. Event Extraction          -> extract_events()
  5. Temporal Expression Det.  -> extract_temporal_expressions() / normalize_date()
  6. Annotated Text Output     -> annotate_text()

Built on top of spaCy (POS tagging, NER, dependency parsing) and dateparser
(normalizing free-text date expressions into real datetime objects).
"""

import spacy
import pandas as pd
import dateparser

# Verbs that are considered too "light" / generic to be meaningful event triggers.
STOP_TRIGGERS = {
    "be", "have", "do", "say", "go", "get", "make", "know", "think",
    "see", "come", "want", "use", "find", "give", "tell", "work",
    "call", "try", "ask", "need", "feel", "become", "leave", "put",
}


def load_model(model_name: str = "en_core_web_sm"):
    """Load and return a spaCy language pipeline."""
    return spacy.load(model_name)


# ---------------------------------------------------------------------------
# A. POS TAGGING
# ---------------------------------------------------------------------------
def pos_tagging(doc) -> pd.DataFrame:
    """
    Generate a Word | Lemma | POS Tag table for every token in the document.
    """
    rows = []
    for tok in doc:
        if tok.is_space:
            continue
        rows.append({
            "Word": tok.text,
            "Lemma": tok.lemma_,
            "POS_Tag": tok.pos_,
            "Fine_Tag": tok.tag_,
            "Dep": tok.dep_,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# B. NAMED ENTITY RECOGNITION
# ---------------------------------------------------------------------------
TARGET_LABELS = {"PERSON", "ORG", "GPE", "DATE", "EVENT", "PRODUCT", "MONEY", "NORP", "LOC", "FAC"}


def extract_entities(doc) -> pd.DataFrame:
    """
    Extract named entities (PERSON, ORG, GPE, DATE, EVENT, and other
    domain-relevant spaCy entity types) with sentence context.
    """
    rows = []
    for ent_id, ent in enumerate(doc.ents, start=1):
        if ent.label_ not in TARGET_LABELS:
            continue
        rows.append({
            "Entity_ID": ent_id,
            "Text": ent.text,
            "Label": ent.label_,
            "Start_Char": ent.start_char,
            "End_Char": ent.end_char,
            "Sentence": ent.sent.text.strip(),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# C. RELATION EXTRACTION (Subject-Verb-Object via dependency parsing)
# ---------------------------------------------------------------------------
def _expand_to_phrase(token):
    """Expand a token to its full noun-phrase-like span using subtree bounds."""
    subtree = list(token.subtree)
    start = min(t.i for t in subtree)
    end = max(t.i for t in subtree) + 1
    return token.doc[start:end].text


def extract_relations(doc) -> pd.DataFrame:
    """
    Walk the dependency tree of every sentence and pull out
    Subject -> Verb -> Object triples.
    """
    rows = []
    rel_id = 1
    for sent in doc.sents:
        for tok in sent:
            if tok.pos_ != "VERB":
                continue
            subjects = [c for c in tok.children if c.dep_ in ("nsubj", "nsubjpass")]
            objects = [c for c in tok.children if c.dep_ in ("dobj", "attr", "oprd")]
            # also capture prepositional objects (e.g. "acquired ... for $32bn")
            preps = [c for c in tok.children if c.dep_ == "prep"]
            prep_objs = []
            for p in preps:
                for c in p.children:
                    if c.dep_ == "pobj":
                        prep_objs.append((p.text, c))

            if not subjects:
                continue

            for subj in subjects:
                subj_text = _expand_to_phrase(subj)
                if objects:
                    for obj in objects:
                        rows.append({
                            "Relation_ID": rel_id,
                            "Subject": subj_text,
                            "Predicate": tok.lemma_,
                            "Object": _expand_to_phrase(obj),
                            "Sentence": sent.text.strip(),
                        })
                        rel_id += 1
                if prep_objs:
                    for prep_text, pobj in prep_objs:
                        rows.append({
                            "Relation_ID": rel_id,
                            "Subject": subj_text,
                            "Predicate": f"{tok.lemma_}_{prep_text}",
                            "Object": _expand_to_phrase(pobj),
                            "Sentence": sent.text.strip(),
                        })
                        rel_id += 1
                if not objects and not prep_objs:
                    # intransitive but still informative (e.g. "X launched")
                    rows.append({
                        "Relation_ID": rel_id,
                        "Subject": subj_text,
                        "Predicate": tok.lemma_,
                        "Object": "",
                        "Sentence": sent.text.strip(),
                    })
                    rel_id += 1
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# D/E. TEMPORAL EXPRESSION DETECTION
# ---------------------------------------------------------------------------
def normalize_date(text: str):
    """Normalize a free-text date expression into a datetime (or None)."""
    if not text:
        return None
    parsed = dateparser.parse(text, settings={"PREFER_DAY_OF_MONTH": "first"})
    return parsed


def extract_temporal_expressions(doc) -> pd.DataFrame:
    """Extract DATE / TIME entities and their normalized datetime values."""
    rows = []
    for ent in doc.ents:
        if ent.label_ in ("DATE", "TIME"):
            rows.append({
                "Text": ent.text,
                "Label": ent.label_,
                "Normalized": normalize_date(ent.text),
                "Sentence": ent.sent.text.strip(),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# D. EVENT EXTRACTION
# ---------------------------------------------------------------------------
def extract_events(doc) -> pd.DataFrame:
    """
    Identify meaningful verbs as EVENT TRIGGERS and attach:
      Event_ID | Trigger | Actor | Object | Date | Sentence | Entity_Count | Relation_Count
    An "actor" is the nsubj of the trigger verb; "object" is dobj/attr/pobj.
    Date is taken from any DATE entity present in the same sentence.
    """
    rows = []
    event_id = 1
    for sent in doc.sents:
        # dates present in this sentence
        sent_dates = [e.text for e in sent.ents if e.label_ == "DATE"]
        sent_date = sent_dates[0] if sent_dates else ""
        # entity count in the sentence (for importance scoring later)
        entity_count = len([e for e in sent.ents if e.label_ in TARGET_LABELS])

        for tok in sent:
            if tok.pos_ != "VERB":
                continue
            if tok.lemma_.lower() in STOP_TRIGGERS:
                continue

            subjects = [c for c in tok.children if c.dep_ in ("nsubj", "nsubjpass")]
            if not subjects:
                continue

            objects = [c for c in tok.children if c.dep_ in ("dobj", "attr", "oprd")]
            if not objects:
                for c in tok.children:
                    if c.dep_ == "prep":
                        objects += [g for g in c.children if g.dep_ == "pobj"]

            actor = _expand_to_phrase(subjects[0])
            obj_text = _expand_to_phrase(objects[0]) if objects else ""

            rows.append({
                "Event_ID": event_id,
                "Trigger": tok.lemma_,
                "Actor": actor,
                "Object": obj_text,
                "Date": sent_date,
                "Normalized_Date": normalize_date(sent_date),
                "Sentence": sent.text.strip(),
                "Entity_Count": entity_count,
            })
            event_id += 1
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# H. ANNOTATED TEXT OUTPUT
# ---------------------------------------------------------------------------
def annotate_text(doc) -> str:
    """
    Produce a human-readable annotated version of the text:
      [Google]ORG acquired [Wiz]ORG on [January 5, 2025]DATE
    """
    out_chunks = []
    for sent in doc.sents:
        text = sent.text
        # Build replacements from entity spans (relative to sentence)
        ents = sorted(sent.ents, key=lambda e: e.start_char)
        cursor = sent.start_char
        pieces = []
        for ent in ents:
            if ent.label_ not in TARGET_LABELS:
                continue
            pieces.append(sent.doc.text[cursor:ent.start_char])
            pieces.append(f"[{ent.text}]{ent.label_}")
            cursor = ent.end_char
        pieces.append(sent.doc.text[cursor:sent.end_char])
        out_chunks.append("".join(pieces).strip())
    return "\n".join(out_chunks)


# ---------------------------------------------------------------------------
# Convenience: run the full extraction stage for a raw text string
# ---------------------------------------------------------------------------
def run_extraction(text: str, nlp=None):
    """Run POS/NER/Relation/Event/Temporal extraction on raw text. Returns a dict of DataFrames + annotated text + spaCy doc."""
    if nlp is None:
        nlp = load_model()
    doc = nlp(text)

    return {
        "doc": doc,
        "pos_df": pos_tagging(doc),
        "entities_df": extract_entities(doc),
        "relations_df": extract_relations(doc),
        "events_df": extract_events(doc),
        "temporal_df": extract_temporal_expressions(doc),
        "annotated_text": annotate_text(doc),
    }
