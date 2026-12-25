# Tests

| File | Covers | Tests |
|---|---|---|
| `phase3/test_phase3.py` | Ring totals kept, zero effect for a radial model, averaging, decision rules | 15 |
| `phase2/test_phase2.py` | Attribution scores, control regions, ring spreading | 9 |
| `phase1/test_issue_865_saliency.py` | Footprints, radial enrichment, bootstrap | 13 |

They import the project and each other's scripts by path, so they do not run from this folder. First do the
"Install into a checkout" step in `../REPRODUCIBILITY.md`, then from that checkout:

```bash
export PYTHONPATH=src
python -m pytest issue_865_phase3/tests
python -m pytest issue_865_phase2/tests
python -m pytest tests/test_issue_865_saliency.py
python -m pytest tests/test_saliency.py      # the project's own tests for the code reused here
```

No GPU, checkpoint or simulator is needed.
