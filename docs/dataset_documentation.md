# Dataset Documentation & Licensing

All datasets used in Looma are publicly available academic datasets inspected prior to preprocessing and model training.

---

## 1. Model 1 — Scientific Research Domain Classification

- **Primary Dataset:** `TimSchopf/arxiv_categories` (Hugging Face Hub)  
  - **Source URL:** https://huggingface.co/datasets/TimSchopf/arxiv_categories  
  - **Task:** Multi-class Scientific Paper Domain Classification (Title + Abstract → Research Category)  
  - **Dataset Size:** 203,961 records (`train`: 163,168 | `validation`: 20,396 | `test`: 20,397)  
  - **Schema:** `id` (string), `title` (string), `abstract` (string), `categories` (List[string] hierarchical arXiv taxonomy paths, e.g., `Computer Science Archive->cs.CV`), `creation_date` (timestamp)  
  - **License:** Derived from public arXiv metadata (CC0 1.0 Public Domain Dedication for arXiv metadata).  
  - **Label Mapping Policy:** Hierarchical arXiv paths are mapped deterministically to 10 canonical academic research domains for clean scientific reporting while preserving original arXiv code traceability:
    1. `Artificial Intelligence` (`cs.AI`)
    2. `Natural Language Processing` (`cs.CL`)
    3. `Computer Vision` (`cs.CV`)
    4. `Machine Learning` (`cs.LG`, `stat.ML`)
    5. `Robotics` (`cs.RO`)
    6. `Software Engineering` (`cs.SE`)
    7. `Data Mining & IR` (`cs.DB`, `cs.IR`)
    8. `Mathematics` (`math.*`)
    9. `Physics` (`physics.*`, `astro-ph.*`, `cond-mat.*`, `quant-ph`, `hep-*`, `gr-qc`, `nucl-*`)
    10. `Biomedical Research` (`q-bio.*`)
  - **Preprocessing & Leakage Prevention:** Deduplication by arXiv `id` and normalized title, stratified train/validation/test partitioning (or official splits verified for zero `id` overlap), class-weighted cross-entropy loss to mitigate domain imbalance.

---

## 2. Model 2 — Scientific Entity and Relation Extraction

- **Primary Dataset:** **SciERC** (University of Washington / AllenAI)  
  - **Source URL:** https://nlp.cs.washington.edu/sciIE/ (also mirrored in JSONL format at `nsusemiehl/SciERC` on Hugging Face)  
  - **Task:** Scientific Named Entity Recognition (NER) and Intra-Sentence Relation Extraction  
  - **Dataset Size:** 500 scientific abstracts from AI/NLP/ML/CV proceedings (`train`: 350 | `dev`: 50 | `test`: 100 documents)  
  - **License:** Academic research release from UW/AllenAI (free for research & educational use).  
  - **Entity Label Set (6 SciERC Categories, BIO-encoded):**
    - `Task`
    - `Method`
    - `Metric`
    - `Material`
    - `OtherScientificTerm`
    - `Generic`
  - **Relation Label Set (7 SciERC Categories + `NO-RELATION`):**
    - `USED-FOR`
    - `FEATURE-OF`
    - `HYPONYM-OF`
    - `PART-OF`
    - `COMPARE`
    - `CONJUNCTION`
    - `EVALUATED-WITH`
  - **Preprocessing:** Document sentences are kept strictly within their original `train`/`dev`/`test` splits (document-level split, zero sentence leakage across splits). Subword BIO alignment assigns `B-`/`I-` only to first subword or propagates cleanly with `-100` loss masking for special/continuation tokens. Relation training generates directed candidate pairs `(e1, e2)` within the same sentence wrapped with `[E1]...[/E1]` and `[E2]...[/E2]` entity markers, with negative sampling for `NO-RELATION` pairs.

---

## 3. Model 3 — Scientific Paper Summarization

- **Primary Dataset:** **SciTLDR** (`allenai/scitldr` / Parquet mirror `Blaise-g/scitldr`)  
  - **Source URL:** https://github.com/allenai/scitldr | https://huggingface.co/datasets/allenai/scitldr  
  - **Task:** Extreme & Section-Aware Scientific Summarization  
  - **Dataset Size:** ~3,229 scientific papers (`train`: 1,992 | `dev`: 619 | `test`: 618 papers; AIC = Abstract + Introduction + Conclusion)  
  - **License:** Apache License 2.0  
  - **Preprocessing:** Source sentences from Abstract/Introduction/Conclusion are joined cleanly, prefixed with `"summarize: "` for T5-small, tokenized up to `max_source_length=512`, and paired with author/expert TLDR targets (`max_target_length=128`). Document-level splits prevent paper leakage.
- **Secondary Long-Document Dataset (Optional Full-Paper Evaluation):** `armanc/scientific_papers` (arXiv subset) for long-document chunking evaluation.
