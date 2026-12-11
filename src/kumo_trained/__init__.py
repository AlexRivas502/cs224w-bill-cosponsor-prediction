"""Train Kumo Engine (NVIDIA's open-source, local relational deep learning runtime) on our two tasks.

Unlike notebook 04 (the frozen Kumo Relational foundation model, used through in-context learning), Kumo Engine
trains a relational GNN on our data. We give it every table with its timestamps and our own training rows: each row
is a bill, our label, the bill's introduction date as its anchor time, and the Congress split. Kumo only lets a
row see graph rows dated on or before its anchor, so the day-0 cutoff of our baselines holds by construction.

`export` writes the tables and training rows, `engine` builds the graph, trains and predicts, and `evaluate`
scores the predictions with the metrics and bootstrap of notebook 03.
"""
