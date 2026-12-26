"""Fit CARES on synthetic device telemetry, score a test period and explain every alarm episode."""
import pandas as pd

from cares import CARES, minmax_scale
from cares.metrics import event_metrics
from cares.synthetic import make_telemetry

data = make_telemetry(seed=3)
train, test = minmax_scale(data.train, data.test)
train = pd.DataFrame(train, columns=data.kpi_names)
test = pd.DataFrame(test, columns=data.kpi_names)

model = CARES(alpha=0.005).fit(train)
result = model.score(test, return_details=True)

m = event_metrics(result.alarms, data.label)
print(f"alarm threshold {result.threshold:.2f}: detected {m['detected']}/{m['n_events']} faults, "
      f"false-alarm rate {m['FAR']:.4f}, mean delay {m['delay']:.1f} steps\n")

for start, end in result.episodes(merge_gap=10):
    device, _ = result.localise(data.groups, start, end)[0]
    kpis = ", ".join(f"{name} ({ev:.1f})" for name, ev in result.explain(start, end, top_k=3))
    print(f"steps {start:5d}-{end - 1:5d}  peak risk {result.risk[start:end].max():5.1f}  device {device}  KPIs: {kpis}")
