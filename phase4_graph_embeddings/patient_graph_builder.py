
import os
import sys
import json
import pickle
import argparse
import uuid
import numpy as np
import networkx as nx

GRAPH_PATH = os.path.join(os.path.dirname(__file__), "..", "phase3_knowledge_graph", "knowledge_graph.gpickle")
EMB_PATH   = os.path.join(os.path.dirname(__file__), "node_embeddings.pkl")

_ner = None
_linker = None
_graph = None
_embeddings = None
_patient_db = None


def _get_ner():
    global _ner
    if _ner is not None:
        return _ner

    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "phase3_knowledge_graph"))
        from phase2_to_phase3 import Phase2NER

        model_path = os.path.join(os.path.dirname(__file__), "..", "phase2_ner_model", "biobert_hierarchical_ner")
        if os.path.isdir(model_path):
            print(f"[NER] Loading real Phase 2 model from {model_path}")
            _ner = Phase2NER(model_path=model_path)
        else:
            print("[NER] Model weights not found — using mock keyword NER (fallback)")
            _ner = Phase2NER(model_path=None)
    except ImportError as e:
        print(f"[NER] Could not import Phase2NER ({e}) — using LLM zero-shot fallback")
        _ner = _FallbackNER()

    return _ner


def _get_linker():
    global _linker
    if _linker is not None:
        return _linker

    try:
        sapbert_index_dir = os.path.join(os.path.dirname(__file__), "..", "phase3_knowledge_graph", "sapbert_faiss_index")
        if os.path.isdir(sapbert_index_dir) and os.path.exists(os.path.join(sapbert_index_dir, "umls.faiss")):
            from spark_chatbot.phase3_knowledge_graph.entity_linker import EntityLinker
            print(f"[Linker] Loading real SapBERT FAISS index from {sapbert_index_dir}")
            _linker = EntityLinker()
            _linker.load_index(sapbert_index_dir)
        else:
            raise FileNotFoundError("SapBERT index not found")
    except (ImportError, FileNotFoundError, Exception) as e:
        print(f"[Linker] Real linker unavailable ({e}) — using inline MockEntityLinker")
        _linker = _InlineMockLinker()

    return _linker


def _get_graph():
    global _graph
    if _graph is not None:
        return _graph

    abs_path = os.path.abspath(GRAPH_PATH)
    if os.path.exists(abs_path):
        print(f"[Graph] Loading from {abs_path}")
        with open(abs_path, "rb") as f:
            _graph = pickle.load(f)
        print(f"[Graph] Loaded: {_graph.number_of_nodes()} nodes, {_graph.number_of_edges()} edges")
    else:
        print(f"[Graph] {abs_path} not found — using inline mock graph")
        _graph = _build_mock_graph()

    return _graph


def _get_embeddings():
    global _embeddings
    if _embeddings is not None:
        return _embeddings

    abs_path = os.path.abspath(EMB_PATH)
    if os.path.exists(abs_path):
        with open(abs_path, "rb") as f:
            _embeddings = pickle.load(f)
        print(f"[Embeddings] Loaded {len(_embeddings)} CUI vectors")
    else:
        print(f"[Embeddings] {abs_path} not found — similarity search disabled")
        _embeddings = {}

    return _embeddings


def _get_patient_db():
    global _patient_db
    if _patient_db is not None:
        return _patient_db

    from spark_chatbot.phase4_graph_embeddings.patient_db import PatientDB
    _patient_db = PatientDB()
    print(f"[DB] SQLite database at {_patient_db.db_path}")
    return _patient_db



class _InlineMockLinker:
    MOCK_MAP = {
        "adhd": ("C4F6A51B", "ADHD"),
        "acne": ("C78EBEA4", "Acne"),
        "adderall": ("CB338DC6", "Adderall"),
        "albuterol": ("C88BD071", "Albuterol"),
        "alendronate": ("CECC4D5E", "Alendronate"),
        "allergic rhinitis": ("C39813C7", "Allergic Rhinitis"),
        "allopurinol": ("C2E4C044", "Allopurinol"),
        "alprazolam": ("CBD0F551", "Alprazolam"),
        "amoxicillin": ("C25A01F7", "Amoxicillin"),
        "anemia": ("CFC45C68", "Anemia"),
        "anxiety": ("C66AB81D", "Anxiety"),
        "arthritis": ("C7AA4859", "Arthritis"),
        "aspirin": ("CC400284", "Aspirin"),
        "asthma": ("CC3B6155", "Asthma"),
        "atorvastatin": ("C58B9FA0", "Atorvastatin"),
        "benzoyl peroxide": ("C36D0A6C", "Benzoyl Peroxide"),
        "bismuth subsalicylate": ("CEFDB6FD", "Bismuth Subsalicylate"),
        "copd": ("CB576DEB", "COPD"),
        "ciprofloxacin": ("C950D42E", "Ciprofloxacin"),
        "depression": ("C75CDE58", "Depression"),
        "eczema": ("C2E5A229", "Eczema"),
        "food poisoning": ("CEF103C8", "Food Poisoning"),
        "gerd": ("CED9E333", "GERD"),
        "glaucoma": ("C6F13A81", "Glaucoma"),
        "gout": ("C660ABD6", "Gout"),
        "heart attack": ("C80EF4FB", "Heart attack"),
        "high cholesterol": ("C9944D1B", "High Cholesterol"),
        "hydrocortisone": ("C071EA78", "Hydrocortisone"),
        "hypertension": ("C01DA3EF", "Hypertension"),
        "hypothyroidism": ("C1EB03B4", "Hypothyroidism"),
        "ibuprofen": ("C60E19E2", "Ibuprofen"),
        "insomnia": ("C866D815", "Insomnia"),
        "iron supplements": ("C7DBA75A", "Iron supplements"),
        "latanoprost": ("C3AE00CE", "Latanoprost"),
        "levothyroxine": ("C3601C82", "Levothyroxine"),
        "lisinopril": ("CEF75784", "Lisinopril"),
        "loratadine": ("CBEA53F5", "Loratadine"),
        "melatonin": ("C1156CCB", "Melatonin"),
        "metformin": ("C3A49605", "Metformin"),
        "migraine": ("CA4964A1", "Migraine"),
        "omeprazole": ("CD00C672", "Omeprazole"),
        "osteoporosis": ("CC9459DC", "Osteoporosis"),
        "penicillin": ("C7179B08", "Penicillin"),
        "pneumonia": ("CB7BF8C9", "Pneumonia"),
        "sertraline": ("CA4B1197", "Sertraline"),
        "strep throat": ("CBA2E557", "Strep Throat"),
        "sumatriptan": ("C4F0E6D5", "Sumatriptan"),
        "tiotropium": ("C17B3751", "Tiotropium"),
        "type 2 diabetes": ("C9D0B926", "Type 2 Diabetes"),
        "uti": ("CDA27879", "UTI"),
        "viral infection": ("C7EA92F5", "Viral infection"),
        "acid reflux": ("C97F95DF", "acid reflux"),
        "back pain": ("C17436DD", "back pain"),
        "blurred vision": ("C77E04D0", "blurred vision"),
        "bone fragility": ("C8D480C9", "bone fragility"),
        "breathlessness": ("C9D4070D", "breathlessness"),
        "chest pain": ("C27A0380", "chest pain"),
        "chest tightness": ("C0FE4CF5", "chest tightness"),
        "chronic cough": ("C4933172", "chronic cough"),
        "diarrhea": ("C29117DC", "diarrhea"),
        "dizziness": ("CD46BBF3", "dizziness"),
        "eye pain": ("C4FD06D2", "eye pain"),
        "facial breakouts": ("C97D4F04", "facial breakouts"),
        "fatigue": ("C5B792CC", "fatigue"),
        "fever": ("C6C15620", "fever"),
        "headache": ("C380F430", "headache"),
        "heartburn": ("C94B2B09", "heartburn"),
        "hyperactivity": ("CCC1E786", "hyperactivity"),
        "itchy skin": ("C699B89C", "itchy skin"),
        "joint pain": ("C0F53C5A", "joint pain"),
        "lack of focus": ("CD48DF62", "lack of focus"),
        "lethargy": ("C74018E0", "lethargy"),
        "nausea": ("C072FF6B", "nausea"),
        "painful urination": ("C6B0B53B", "painful urination"),
        "pale skin": ("C78932C2", "pale skin"),
        "palpitations": ("C68DCF61", "palpitations"),
        "pelvic pain": ("CF2A063A", "pelvic pain"),
        "productive cough": ("CF91866C", "productive cough"),
        "red rashes": ("C9ED618C", "red rashes"),
        "redness": ("C2E290CC", "redness"),
        "runny nose": ("CA292B41", "runny nose"),
        "sadness": ("CB8AD212", "sadness"),
        "shortness of breath": ("C02802EA", "shortness of breath"),
        "sleeplessness": ("C0FADC69", "sleeplessness"),
        "sneezing": ("C0EA79EF", "sneezing"),
        "sore throat": ("CF8843A8", "sore throat"),
        "stiffness": ("C086E8B5", "stiffness"),
        "sweating": ("C3AE8308", "sweating"),
        "swelling": ("CF7E1225", "swelling"),
        "swollen lymph nodes": ("C3ABC304", "swollen lymph nodes"),
        "thirst": ("CD18A8AC", "thirst"),
        "throbbing headache": ("C4A71E55", "throbbing headache"),
        "toe pain": ("C5BBB0B9", "toe pain"),
        "vision loss": ("CFD887F0", "vision loss"),
        "vomiting": ("C7ED7266", "vomiting"),
        "weakness": ("C0171FBF", "weakness"),
        "weight gain": ("C87D866E", "weight gain"),
        "wheezing": ("C725D713", "wheezing"),
    }

    def link(self, text: str, top_k: int = 1) -> list[dict]:
        key = text.lower().strip()
        if key in self.MOCK_MAP:
            cui, name = self.MOCK_MAP[key]
            return [{"cui": cui, "name": name, "score": 1.0}]
            
        for term, (cui, name) in self.MOCK_MAP.items():
            if term in key:
                return [{"cui": cui, "name": name, "score": 0.85}]
                
        return [{"cui": f"UNKNOWN_{key[:8].upper()}", "name": text, "score": 0.0}]


import urllib.request
import json

class _FallbackNER:
    _VOCAB = {
        "headache": "Symptom", "fever": "Symptom", "cough": "Symptom",
        "nausea": "Symptom", "fatigue": "Symptom", "dizziness": "Symptom",
        "chest pain": "Symptom", "shortness of breath": "Symptom",
        "pain": "Symptom", "vomiting": "Symptom", "wheezing": "Symptom",
        "diabetes": "Disease", "type 2 diabetes": "Disease",
        "hypertension": "Disease", "heart failure": "Disease",
        "asthma": "Disease", "migraine": "Disease", "stroke": "Disease",
        "viral infection": "Disease", "heart attack": "Disease",
        "pneumonia": "Disease", "copd": "Disease",
        "ibuprofen": "Medication", "metformin": "Medication",
        "aspirin": "Medication", "insulin": "Medication",
        "ecg": "Procedure", "mri": "Procedure", "ct scan": "Procedure",
        "blood test": "Procedure",
    }

    def extract(self, text: str) -> list[dict]:
        try:
            return self._extract_llm(text)
        except Exception as e:
            print(f"[NER] LLM zero-shot extraction failed ({e}). Falling back to dictionary.")
            return self._extract_dict(text)

    def _get_ollama_url(self):
        import subprocess, os
        try:
            result = subprocess.check_output(["wsl", "hostname", "-I"], text=True, timeout=5)
            ip = result.split()[0]
            os.environ["NO_PROXY"] = f"localhost,127.0.0.1,::1,{ip}"
            return f"http://{ip}:11434"
        except Exception:
            return "http://127.0.0.1:11434"

    def _extract_llm(self, text: str) -> list[dict]:
        prompt = (
            "You are a clinical NER system. Extract medical conditions, symptoms, and medications from the text.\n"
            "Output ONLY a valid JSON array of objects with keys 'text' (exact phrase) and 'label' (Disease, Symptom, or Medication).\n"
            "Do not include any other text.\n"
            f"Text: {text}"
        )
        data = {
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False,
            "format": "json"
        }
        ollama_base = self._get_ollama_url()
        req = urllib.request.Request(
            f"{ollama_base}/api/generate",
            data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            resp = json.loads(r.read())["response"]
            
        extracted = json.loads(resp)
        found = []
        text_lower = text.lower()
        
        if isinstance(extracted, dict):
            if "text" in extracted and "label" in extracted:
                extracted = [extracted]
            else:
                for val in extracted.values():
                    if isinstance(val, list):
                        extracted = val
                        break
                    
        if not isinstance(extracted, list):
            extracted = []

        used = set()
        for item in extracted:
            if not isinstance(item, dict): continue
            phrase = item.get("text", "")
            label = item.get("label", "Unknown")
            if not phrase: continue
            
            idx = text_lower.find(phrase.lower())
            if idx != -1:
                end = idx + len(phrase)
                positions = set(range(idx, end))
                if positions.isdisjoint(used):
                    found.append({
                        "text": text[idx:end], 
                        "label": label,
                        "start": idx, 
                        "end": end, 
                        "type_l2": "Unknown", 
                        "conf_l1": 0.95
                    })
                    used.update(positions)
        return sorted(found, key=lambda x: x["start"])

    def _extract_dict(self, text: str) -> list[dict]:
        text_lower = text.lower()
        found = []
        used = set()
        for phrase in sorted(self._VOCAB.keys(), key=len, reverse=True):
            start = 0
            while True:
                idx = text_lower.find(phrase, start)
                if idx == -1:
                    break
                end = idx + len(phrase)
                positions = set(range(idx, end))
                if positions.isdisjoint(used):
                    found.append({
                        "text": text[idx:end], "label": self._VOCAB[phrase],
                        "start": idx, "end": end, "type_l2": "Unknown", "conf_l1": 1.0,
                    })
                    used.update(positions)
                start = idx + 1
        return sorted(found, key=lambda x: x["start"])



def _build_mock_graph() -> nx.DiGraph:
    import networkx as nx
    G = nx.DiGraph()
    
    terms = [
        ('Hypertension', 'Disease'), ('dizziness', 'Symptom'), ('blurred vision', 'Symptom'),
        ('Lisinopril', 'Medication'), ('Asthma', 'Disease'), ('wheezing', 'Symptom'),
        ('shortness of breath', 'Symptom'), ('Albuterol', 'Medication'), ('GERD', 'Disease'),
        ('heartburn', 'Symptom'), ('acid reflux', 'Symptom'), ('Omeprazole', 'Medication'),
        ('Arthritis', 'Disease'), ('joint pain', 'Symptom'), ('stiffness', 'Symptom'),
        ('Ibuprofen', 'Medication'), ('Depression', 'Disease'), ('fatigue', 'Symptom'),
        ('sadness', 'Symptom'), ('Sertraline', 'Medication'), ('Anxiety', 'Disease'),
        ('palpitations', 'Symptom'), ('sweating', 'Symptom'), ('Alprazolam', 'Medication'),
        ('High Cholesterol', 'Disease'), ('chest tightness', 'Symptom'), ('Atorvastatin', 'Medication'),
        ('Migraine', 'Disease'), ('throbbing headache', 'Symptom'), ('nausea', 'Symptom'),
        ('Sumatriptan', 'Medication'), ('Hypothyroidism', 'Disease'), ('weight gain', 'Symptom'),
        ('lethargy', 'Symptom'), ('Levothyroxine', 'Medication'), ('Insomnia', 'Disease'),
        ('sleeplessness', 'Symptom'), ('Melatonin', 'Medication'), ('Anemia', 'Disease'),
        ('weakness', 'Symptom'), ('pale skin', 'Symptom'), ('Iron supplements', 'Medication'),
        ('Osteoporosis', 'Disease'), ('back pain', 'Symptom'), ('bone fragility', 'Symptom'),
        ('Alendronate', 'Medication'), ('UTI', 'Disease'), ('painful urination', 'Symptom'),
        ('pelvic pain', 'Symptom'), ('Ciprofloxacin', 'Medication'), ('Allergic Rhinitis', 'Disease'),
        ('sneezing', 'Symptom'), ('runny nose', 'Symptom'), ('Loratadine', 'Medication'),
        ('Eczema', 'Disease'), ('itchy skin', 'Symptom'), ('red rashes', 'Symptom'),
        ('Hydrocortisone', 'Medication'), ('Gout', 'Disease'), ('toe pain', 'Symptom'),
        ('swelling', 'Symptom'), ('Allopurinol', 'Medication'), ('Acne', 'Disease'),
        ('facial breakouts', 'Symptom'), ('redness', 'Symptom'), ('Benzoyl Peroxide', 'Medication'),
        ('ADHD', 'Disease'), ('lack of focus', 'Symptom'), ('hyperactivity', 'Symptom'),
        ('Adderall', 'Medication'), ('Glaucoma', 'Disease'), ('eye pain', 'Symptom'),
        ('vision loss', 'Symptom'), ('Latanoprost', 'Medication'), ('COPD', 'Disease'),
        ('chronic cough', 'Symptom'), ('breathlessness', 'Symptom'), ('Tiotropium', 'Medication'),
        ('Pneumonia', 'Disease'), ('fever', 'Symptom'), ('productive cough', 'Symptom'),
        ('Amoxicillin', 'Medication'), ('Strep Throat', 'Disease'), ('sore throat', 'Symptom'),
        ('swollen lymph nodes', 'Symptom'), ('Penicillin', 'Medication'), ('Food Poisoning', 'Disease'),
        ('vomiting', 'Symptom'), ('diarrhea', 'Symptom'), ('Bismuth Subsalicylate', 'Medication'),
        ('Viral infection', 'Disease'), ('headache', 'Symptom'), ('Heart attack', 'Disease'),
        ('chest pain', 'Symptom'), ('Aspirin', 'Medication'), ('Type 2 Diabetes', 'Disease'),
        ('thirst', 'Symptom'), ('Metformin', 'Medication')
    ]
    edges = [
        ('Lisinopril', 'Hypertension', 'treats'),
        ('dizziness', 'Hypertension', 'manifestation_of'),
        ('blurred vision', 'Hypertension', 'manifestation_of'),
        ('Albuterol', 'Asthma', 'treats'),
        ('wheezing', 'Asthma', 'manifestation_of'),
        ('shortness of breath', 'Asthma', 'manifestation_of'),
        ('Omeprazole', 'GERD', 'treats'),
        ('heartburn', 'GERD', 'manifestation_of'),
        ('acid reflux', 'GERD', 'manifestation_of'),
        ('Ibuprofen', 'Arthritis', 'treats'),
        ('joint pain', 'Arthritis', 'manifestation_of'),
        ('stiffness', 'Arthritis', 'manifestation_of'),
        ('Sertraline', 'Depression', 'treats'),
        ('fatigue', 'Depression', 'manifestation_of'),
        ('sadness', 'Depression', 'manifestation_of'),
        ('Alprazolam', 'Anxiety', 'treats'),
        ('palpitations', 'Anxiety', 'manifestation_of'),
        ('sweating', 'Anxiety', 'manifestation_of'),
        ('Atorvastatin', 'High Cholesterol', 'treats'),
        ('chest tightness', 'High Cholesterol', 'manifestation_of'),
        ('fatigue', 'High Cholesterol', 'manifestation_of'),
        ('Sumatriptan', 'Migraine', 'treats'),
        ('throbbing headache', 'Migraine', 'manifestation_of'),
        ('nausea', 'Migraine', 'manifestation_of'),
        ('Levothyroxine', 'Hypothyroidism', 'treats'),
        ('weight gain', 'Hypothyroidism', 'manifestation_of'),
        ('lethargy', 'Hypothyroidism', 'manifestation_of'),
        ('Melatonin', 'Insomnia', 'treats'),
        ('sleeplessness', 'Insomnia', 'manifestation_of'),
        ('fatigue', 'Insomnia', 'manifestation_of'),
        ('Iron supplements', 'Anemia', 'treats'),
        ('weakness', 'Anemia', 'manifestation_of'),
        ('pale skin', 'Anemia', 'manifestation_of'),
        ('Alendronate', 'Osteoporosis', 'treats'),
        ('back pain', 'Osteoporosis', 'manifestation_of'),
        ('bone fragility', 'Osteoporosis', 'manifestation_of'),
        ('Ciprofloxacin', 'UTI', 'treats'),
        ('painful urination', 'UTI', 'manifestation_of'),
        ('pelvic pain', 'UTI', 'manifestation_of'),
        ('Loratadine', 'Allergic Rhinitis', 'treats'),
        ('sneezing', 'Allergic Rhinitis', 'manifestation_of'),
        ('runny nose', 'Allergic Rhinitis', 'manifestation_of'),
        ('Hydrocortisone', 'Eczema', 'treats'),
        ('itchy skin', 'Eczema', 'manifestation_of'),
        ('red rashes', 'Eczema', 'manifestation_of'),
        ('Allopurinol', 'Gout', 'treats'),
        ('toe pain', 'Gout', 'manifestation_of'),
        ('swelling', 'Gout', 'manifestation_of'),
        ('Benzoyl Peroxide', 'Acne', 'treats'),
        ('facial breakouts', 'Acne', 'manifestation_of'),
        ('redness', 'Acne', 'manifestation_of'),
        ('Adderall', 'ADHD', 'treats'),
        ('lack of focus', 'ADHD', 'manifestation_of'),
        ('hyperactivity', 'ADHD', 'manifestation_of'),
        ('Latanoprost', 'Glaucoma', 'treats'),
        ('eye pain', 'Glaucoma', 'manifestation_of'),
        ('vision loss', 'Glaucoma', 'manifestation_of'),
        ('Tiotropium', 'COPD', 'treats'),
        ('chronic cough', 'COPD', 'manifestation_of'),
        ('breathlessness', 'COPD', 'manifestation_of'),
        ('Amoxicillin', 'Pneumonia', 'treats'),
        ('fever', 'Pneumonia', 'manifestation_of'),
        ('productive cough', 'Pneumonia', 'manifestation_of'),
        ('Penicillin', 'Strep Throat', 'treats'),
        ('sore throat', 'Strep Throat', 'manifestation_of'),
        ('swollen lymph nodes', 'Strep Throat', 'manifestation_of'),
        ('Bismuth Subsalicylate', 'Food Poisoning', 'treats'),
        ('vomiting', 'Food Poisoning', 'manifestation_of'),
        ('diarrhea', 'Food Poisoning', 'manifestation_of'),
        ('Ibuprofen', 'Viral infection', 'treats'),
        ('headache', 'Viral infection', 'manifestation_of'),
        ('fever', 'Viral infection', 'manifestation_of'),
        ('Aspirin', 'Heart attack', 'treats'),
        ('chest pain', 'Heart attack', 'manifestation_of'),
        ('shortness of breath', 'Heart attack', 'manifestation_of'),
        ('Metformin', 'Type 2 Diabetes', 'treats'),
        ('fatigue', 'Type 2 Diabetes', 'manifestation_of'),
        ('thirst', 'Type 2 Diabetes', 'manifestation_of')
    ]

    try:
        linker = _get_linker()
        term_to_cui = {}
        for term, t_type in terms:
            res = linker.link(term, top_k=1)
            if res:
                cui = res[0]["cui"]
                name = res[0]["name"]
                term_to_cui[term] = cui
                if not G.has_node(cui):
                    G.add_node(cui, name=name, type_l1=t_type, type_l2="General", tui="T000")

        for src, tgt, rel in edges:
            if src in term_to_cui and tgt in term_to_cui:
                G.add_edge(term_to_cui[src], term_to_cui[tgt], rel=rel)
    except Exception as e:
        print(f"[Graph] Error building expanded mock graph: {e}")
        G.add_node("C0018681", name="Headache", type_l1="Symptom")

    return G



def get_graph_context(G: nx.DiGraph, cui: str) -> dict:
    if cui not in G:
        return {"in_graph": False, "outgoing": [], "incoming": []}
    outgoing = [
        {"rel": data["rel"], "target_cui": tgt, "target_name": G.nodes[tgt].get("name", tgt),
         "target_type": G.nodes[tgt].get("type_l1", "Unknown")}
        for _, tgt, data in G.out_edges(cui, data=True)
    ]
    incoming = [
        {"rel": data["rel"], "source_cui": src, "source_name": G.nodes[src].get("name", src),
         "source_type": G.nodes[src].get("type_l1", "Unknown")}
        for src, _, data in G.in_edges(cui, data=True)
    ]
    return {"in_graph": True, "outgoing": outgoing, "incoming": incoming}


def faiss_similar(embeddings: dict, query_cui: str, top_k: int = 5) -> list[dict]:
    if not embeddings or query_cui not in embeddings:
        return []

    from sklearn.metrics.pairwise import cosine_similarity as cos_sim
    cuis   = list(embeddings.keys())
    matrix = np.stack([embeddings[c] for c in cuis], axis=0).astype("float32")
    query  = embeddings[query_cui].reshape(1, -1)
    sims   = cos_sim(query, matrix)[0]
    ranked = sorted(enumerate(sims), key=lambda x: -x[1])

    query_idx = cuis.index(query_cui)
    results = []
    for idx, score in ranked:
        if idx == query_idx:
            continue
        results.append({"cui": cuis[idx], "score": float(round(score, 4))})
        if len(results) == top_k:
            break
    return results



def build_patient_subgraph(raw_text: str, patient_id: str = None) -> dict:
    if patient_id is None:
        patient_id = str(uuid.uuid4())

    ner        = _get_ner()
    linker     = _get_linker()
    G          = _get_graph()
    embeddings = _get_embeddings()
    db         = _get_patient_db()

    raw_entities = ner.extract(raw_text)
    if not raw_entities:
        full_context = db.get_subgraph_json(patient_id)
        if full_context["node_count"] > 0:
            return {
                "patient_id":       patient_id,
                "input_text":       raw_text,
                "new_entities":     [],
                "subgraph_context": full_context["subgraph_context"],
                "node_count":       full_context["node_count"],
                "edge_count":       full_context["edge_count"],
            }
        else:
            return {
                "patient_id": patient_id,
                "input_text": raw_text,
                "new_entities": [],
                "error": "No entities recognised by NER",
                "subgraph_context": [],
                "node_count": 0,
                "edge_count": 0,
            }

    print(f"[NER] Extracted {len(raw_entities)} entities: {[e['text'] for e in raw_entities]}")

    linked_entities = []
    for ent in raw_entities:
        results = linker.link(ent["text"], top_k=1)
        if not results or results[0].get("score", 0) < 0.3:
            print(f"  [SKIP] Could not link '{ent['text']}'")
            continue
        best = results[0]
        linked_entities.append({
            "text":       ent["text"],
            "label":      ent["label"],
            "type_l2":    ent.get("type_l2", "Unknown"),
            "cui":        best["cui"],
            "cui_name":   best["name"],
            "link_score": best["score"],
        })
        print(f"  [LINK] '{ent['text']}' → {best['cui']} ({best['name']}) score={best['score']:.2f}")

    if not linked_entities:
        return {
            "patient_id": patient_id,
            "input_text": raw_text,
            "new_entities": [],
            "error": "No entities could be linked to UMLS CUIs",
            "subgraph_context": [],
            "node_count": 0,
            "edge_count": 0,
        }

    new_nodes = []
    new_edges = []
    seen_cuis = set()

    for entity in linked_entities:
        cui = entity["cui"]
        link_score = entity["link_score"]

        node_data = G.nodes.get(cui, {})
        new_nodes.append({
            "cui":     cui,
            "name":    entity["cui_name"],
            "type_l1": entity["label"],
            "type_l2": node_data.get("type_l2", entity.get("type_l2", "Unknown")),
            "source":  "direct",
            "relevance": round(link_score, 4),
        })
        seen_cuis.add(cui)

        gc = get_graph_context(G, cui)
        for out_rel in gc.get("outgoing", []):
            tgt_cui = out_rel["target_cui"]
            if tgt_cui not in seen_cuis:
                tgt_data = G.nodes.get(tgt_cui, {})
                new_nodes.append({
                    "cui":     tgt_cui,
                    "name":    out_rel["target_name"],
                    "type_l1": out_rel["target_type"],
                    "type_l2": tgt_data.get("type_l2", "Unknown"),
                    "source":  "neighbour",
                    "relevance": round(0.8 * link_score, 4),
                })
                seen_cuis.add(tgt_cui)
            new_edges.append({
                "source_cui": cui,
                "target_cui": tgt_cui,
                "rel":        out_rel["rel"],
            })

        for in_rel in gc.get("incoming", []):
            src_cui = in_rel["source_cui"]
            if src_cui not in seen_cuis:
                src_data = G.nodes.get(src_cui, {})
                new_nodes.append({
                    "cui":     src_cui,
                    "name":    in_rel["source_name"],
                    "type_l1": in_rel["source_type"],
                    "type_l2": src_data.get("type_l2", "Unknown"),
                    "source":  "neighbour",
                    "relevance": round(0.8 * link_score, 4),
                })
                seen_cuis.add(src_cui)
            new_edges.append({
                "source_cui": src_cui,
                "target_cui": cui,
                "rel":        in_rel["rel"],
            })

        similar = faiss_similar(embeddings, cui, top_k=3)
        for s in similar:
            s_cui = s["cui"]
            if s_cui not in seen_cuis:
                s_data = G.nodes.get(s_cui, {})
                new_nodes.append({
                    "cui":     s_cui,
                    "name":    s_data.get("name", s_cui),
                    "type_l1": s_data.get("type_l1", "Unknown"),
                    "type_l2": s_data.get("type_l2", "Unknown"),
                    "source":  "similar",
                    "relevance": round(s["score"], 4),
                })
                seen_cuis.add(s_cui)

    db.merge_subgraph(patient_id, new_nodes, new_edges)
    print(f"[DB] Merged {len(new_nodes)} nodes, {len(new_edges)} edges for patient {patient_id}")

    full_context = db.get_subgraph_json(patient_id)

    return {
        "patient_id":       patient_id,
        "input_text":       raw_text,
        "new_entities":     [e["text"] for e in linked_entities],
        "subgraph_context": full_context["subgraph_context"],
        "node_count":       full_context["node_count"],
        "edge_count":       full_context["edge_count"],
    }



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Patient Subgraph Builder")
    parser.add_argument("--text", type=str,
                        default="I have a severe headache and a fever. I took ibuprofen.",
                        help="Raw patient query text")
    parser.add_argument("--patient-id", type=str, default=None,
                        help="Patient session ID (auto-generated if absent)")
    args = parser.parse_args()

    result = build_patient_subgraph(args.text, patient_id=args.patient_id)

    print("\n" + "=" * 60)
    print("PATIENT SUBGRAPH CONTEXT (Phase 5 Ollama input)")
    print("=" * 60)
    print(json.dumps(result, indent=2))
    print(f"\n✓ Patient subgraph built: {result['node_count']} nodes, {result['edge_count']} edges")
    print(f"  Patient ID: {result['patient_id']}")
