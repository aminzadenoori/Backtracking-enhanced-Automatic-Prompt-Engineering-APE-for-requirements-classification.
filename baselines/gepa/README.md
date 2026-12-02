# GEPA baseline

`gepa_baseline.py` runs [GEPA](https://github.com/gepa-ai/gepa) (Genetic-Pareto;
Agrawal et al., ICLR 2026) as an APE baseline under the same protocol as BT-APE
and PE2 (paper, Appendix D):

- the same 30/30/40 pool/val/test split (pass `--split-file` to share BT-APE's split);
- only the class definitions are optimised; the system prompt and zero-shot
  scaffold (Appendix H) stay fixed;
- the same 7–8B model is task model and reflection model;
- every classification uses 3-run majority voting at temperature 0;
- reflection minibatches of 4 examples from D_pool; Merge disabled;
- a metric-call budget matched to what BT-APE spends in `N_max = 20` iterations;
- the final prompt is selected by validation weighted F1 and scored once on D_test.

Each run writes a JSON with test weighted F1, per-class F1 and cost metrics
(input/output tokens and wall-clock, split into candidate generation and the full
optimisation loop), a CSV of every candidate explored, and the split used.

```bash
pip install -e ".[gepa]"
# real run against an OpenAI-compatible endpoint (vLLM, Ollama)
python baselines/gepa/gepa_baseline.py --data promise_nfr.csv --positive F \
    --model meta-llama/Meta-Llama-3-8B-Instruct \
    --base-url http://localhost:8000/v1 --seed 0 --out results/gepa
# dry run with a toy model (no LLM needed)
python baselines/gepa/gepa_baseline.py --data datasets/sample_functional.csv \
    --positive Functional --backend mock --out /tmp/gepa_dry
```

`definitions_uninformed_example.txt` shows the expected format of `--definitions`
(one `Class: definition` per line).
