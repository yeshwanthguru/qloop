"""Ask the decision rule how to call a remote planner.   python examples/decision_rule.py"""
from qloop.rule import recommend

T = 3.3     # seconds of robot motion per batch of tasks
for L, queue in ((0.2, "parallel"), (2.0, "serial"), (10.0, "serial"), (10.0, "parallel")):
    print(f"latency {L:5.1f} s, {queue:8s} queue -> {recommend(L, T, queue)}")
