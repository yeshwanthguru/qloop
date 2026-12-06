# Changelog

## 0.2.0
* `qloop.viz`: record a control-loop episode (`record_episode`) and draw it as a real-time GIF (`save_gif`) or a strip of snapshots (`save_frames`). New `viz` extra (matplotlib).
* `qloop.measure`: time the round trip of your own planner service (`measure`, `summarize`) and feed a latency quantile to the decision rule (`advise`). Also runs as `python -m qloop.measure`, offline with `--simulate` or on IBM hardware under a QPU-time budget.
* `qloop.model`: instant scheduling model of a stream (`stream_ratio`, `fit_alpha`, `estimate_alpha`, `block_threshold`, `full_gain_latency`).
* `qloop.replay`: replay a stream with measured, variable latencies; `loopsim.stream_total_time` and `stream_batches` now also accept one latency per request.
* `qloop.classical`: simulated-annealing baselines (`anneal`, `sa_true`, `sa_surrogate_rerank`) and `exact_enumeration`, `true_ratio`.
* `qloop.exact`: exact mixed-integer solution of the plain Ising instance.
* `qloop.three_robot`: balanced three-robot assignment problem with QAOA, scoring and classical baselines.
* `qloop.gpu`: optional CuPy version of the QAOA angle tuning.
* `qloop.bloch`: exact and tomographic single-qubit Bloch vectors.
* New examples `watch_episode.py`, `measure_latency.py` and `model_vs_loop.py`.
* `qloop.viz` shows the idle wait of a blocking episode; `examples/make_figures.py` regenerates every figure in `docs/`.

## 0.1.0
First release. Backend interface (ideal and noisy simulators, offline device models, IBM Quantum hardware with a budget guard), latency injector, PyBullet control loop with blocking, asynchronous and lookahead integration (`qloop.loopsim`, `qloop.live`), QAOA for two-robot waypoint assignment with classical baselines, and a decision rule (`qloop.rule`).
