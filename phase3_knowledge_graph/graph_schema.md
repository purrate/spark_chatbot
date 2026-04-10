# Phase 3 — Knowledge Graph Schema

## Node Types

Every node in the graph represents a **UMLS concept** and carries the following attributes:

| Attribute    | Type   | Description                                      |
|--------------|--------|--------------------------------------------------|
| `cui`        | str    | UMLS Concept Unique Identifier (primary key)     |
| `name`       | str    | Canonical preferred name from MRCONSO            |
| `type_l1`    | str    | Coarse label: `Disease`, `Symptom`, `Medication`, `Procedure`, `HealthCareActivity` |
| `type_l2`    | str    | Fine-grained sub-type (see table below)          |
| `tui`        | str    | UMLS Semantic Type Identifier                    |
| `sources`    | list   | List of source vocabularies (e.g. `SNOMEDCT_US`) |

### L1 → L2 Sub-type Mapping

| L1 (`type_l1`)       | L2 values (`type_l2`)                                        | TUI(s)         |
|----------------------|--------------------------------------------------------------|----------------|
| `Disease`            | `Active Condition`, `Medical History`, `Pathologic Function` | T047           |
| `Symptom`            | `Primary Symptom`, `Associated Pain`                         | T184           |
| `Medication`         | `Prescription Drug`, `OTC`, `Administration Route`           | T121, T200     |
| `Procedure`          | `Diagnostic Test`, `Therapeutic Surgery`                     | T060, T061     |
| `HealthCareActivity` | *(no sub-types defined)*                                     | T058           |

---

## Edge Types (Relationships)

Only these 4 UMLS relationship types are stored in the graph. All other UMLS edges are discarded.

| Edge Label        | Source Node Type         | Target Node Type          | UMLS REL / RELA       |
|-------------------|--------------------------|---------------------------|-----------------------|
| `manifestation_of`| `Symptom` (T184)         | `Disease` (T047)          | `manifestation_of`    |
| `treats`          | `Medication` / `Procedure` | `Disease` / `Symptom`   | `may_treat`, `treats` |
| `causes`          | `Disease` (T047)         | `Symptom` or `Disease`    | `causes`, `affects`   |
| `contraindicates` | `Medication`             | `Medication`              | `contraindicated_with`|

### Edge Attributes

| Attribute   | Type  | Description                                    |
|-------------|-------|------------------------------------------------|
| `rel`       | str   | Relationship label (one of the 4 above)        |
| `source_vocab` | str | UMLS vocabulary this relation comes from    |
| `confidence`   | float | 1.0 for UMLS-sourced; 0.0–1.0 for inferred |

---

## FAISS / SapBERT CUI Index

- **Model:** `cambridgeltl/SapBERT-from-PubMedBERT-fulltext`
- **Vector dim:** 768 (CLS token, L2-normalised)
- **Index type:** `faiss.IndexFlatIP` (inner product = cosine after L2 normalisation)
- **Stored files:**
  - `sapbert_faiss_index/umls.faiss` — binary FAISS index
  - `sapbert_faiss_index/metadata.json` — parallel lists: `{"cuis": [...], "names": [...]}`

---

## TUI → L1 Label Map (used in build_graph.py)

```python
TUI_TO_L1 = {
    "T047": "Disease",
    "T184": "Symptom",
    "T121": "Medication",
    "T200": "Medication",
    "T060": "Procedure",
    "T061": "Procedure",
    "T058": "HealthCareActivity",
}
```

## Allowed RELA values (used to filter MRREL.RRF)

```python
ALLOWED_RELA = {
    "manifestation_of",
    "may_treat",
    "treats",
    "causes",
    "affects",
    "contraindicated_with",
}
```
