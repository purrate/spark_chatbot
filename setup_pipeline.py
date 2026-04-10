"""
setup_pipeline.py
One-command setup: generates data, trains models, builds graph & embeddings.

Usage:
    python setup_pipeline.py          # Run full pipeline
    python setup_pipeline.py --skip-train  # Skip NER training (use existing model)
"""
import subprocess
import sys
import os
import time

STEPS = [
    ("Phase 1a", "Generate training data",     ["python", "generate_synthetic_data.py"]),
    ("Phase 1b", "Generate test data",          ["python", "generate_test_data.py"]),
    ("Phase 2",  "Train NER model",             ["python", "train_ner.py"]),
    ("Phase 2b", "Evaluate NER model",          ["python", "evaluate_ner.py"]),
    ("Phase 3a", "Build knowledge graph",       ["python", "phase3_knowledge_graph/build_graph.py", "--mock"]),
    ("Phase 3b", "Build SapBERT FAISS index",   ["python", "phase3_knowledge_graph/build_sapbert_index.py"]),
    ("Phase 4a", "Generate graph embeddings",   ["python", "phase4_graph_embeddings/metapath2vec.py"]),
    ("Phase 4b", "Build embedding FAISS index", ["python", "phase4_graph_embeddings/lsh_index.py"]),
]

def run_step(label, desc, cmd, cwd):
    print(f"\n{'='*60}")
    print(f"  {label}: {desc}")
    print(f"  Command: {' '.join(cmd)}")
    print(f"{'='*60}\n")
    t0 = time.time()
    result = subprocess.run(cmd, cwd=cwd)
    elapsed = round(time.time() - t0, 1)
    if result.returncode != 0:
        print(f"\n✗ {label} FAILED (exit code {result.returncode})")
        sys.exit(1)
    print(f"\n✓ {label} completed in {elapsed}s")

def main():
    skip_train = "--skip-train" in sys.argv
    root = os.path.dirname(os.path.abspath(__file__))

    print("\n" + "="*60)
    print("  MediCoT — Full Pipeline Setup")
    print("  This will generate data, train models, and build indexes.")
    if skip_train:
        print("  (Skipping NER training — using existing model)")
    print("="*60)

    for label, desc, cmd in STEPS:
        if skip_train and label == "Phase 2":
            print(f"\n⏭  Skipping {label}: {desc}")
            continue
        run_step(label, desc, cmd, root)

    print("\n" + "="*60)
    print("  ✅ All phases complete!")
    print("")
    print("  To start the chatbot:")
    print("    1. Make sure Ollama is running: ollama serve")
    print("    2. Pull a model: ollama pull llama3.2")
    print("    3. Start the server:")
    print("       python -m uvicorn phase6_deployment.api:app --port 8000")
    print("    4. Open http://localhost:8000")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
