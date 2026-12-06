# Changelog

## 0.2.0
* `qloop.viz`: record a control-loop episode (`record_episode`) and draw it as a real-time GIF (`save_gif`) or a strip of snapshots (`save_frames`). New `viz` extra (matplotlib).
* `qloop.measure`: time the round trip of your own planner service (`measure`, `summarize`) and feed a latency quantile to the decision rule (`advise`). Also runs as `python -m qloop.measure`, offline with `--simulate` or on IBM hardware under a QPU-time budget.
* New examples `watch_episode.py` and `measure_latency.py`.

## 0.1.0
First release. Backend interface (ideal and noisy simulators, offline device models, IBM Quantum hardware with a budget guard), latency injector, PyBullet control loop with blocking, asynchronous and lookahead integration (`qloop.loopsim`, `qloop.live`), QAOA for two-robot waypoint assignment with classical baselines, and a decision rule (`qloop.rule`).
