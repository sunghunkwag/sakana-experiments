# Sakana CMM × Plastic CTM T8: selecting which memory to read

This is a local bounded synthetic study, not a result published by Sakana AI. PROTOCOL.md and FROZEN.sha256 specify the predeclared comparison and gate; UPSTREAM.json records pinned official source files. Per-seed predictions and labels, which include all queries per history, are in raw/. summary.json is derived from them. Check the result report for interpretation.

To reproduce, use Python 3.12 and PyTorch CPU 2.15.0, then run ./reproduce.sh. To reuse existing checkouts, supply UPSTREAM with a path containing cmm/ and plastic/ at the pinned commits. Their six loaded source blobs are verified before training. To regenerate the summary from the ZIP, run python3 summarize.py raw.

Both trained arms have identical trainable parameters and same training inputs and steps; final query reads do not affect the recurrent state. They project a query and slots in the same dimensions. In the comparison, only query-dependent mixing is replaced by a uniform mean. The synthetic dictionary reference is not neural or budget-matched. Exact matching on this fixture says nothing about general intelligence.
