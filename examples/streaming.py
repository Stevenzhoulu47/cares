"""Score a live stream one observation at a time and report incidents as they open and close.

An incident opens at the first alarm and closes after ``HOLD`` consecutive quiet steps.
"""
from cares import CARES, StreamingMonitor, minmax_scale
from cares.synthetic import make_telemetry

HOLD = 10

data = make_telemetry(seed=5)
train, test = minmax_scale(data.train, data.test)
model = CARES().fit(train)
monitor = StreamingMonitor(model)

opened, last_alarm, peak = None, None, 0.0
for x in test:
    step = monitor.update(x)
    if step.alarm:
        if opened is None:
            opened, peak = step.t, 0.0
            print(f"t={step.t:5d}  incident opened  strongest KPI: {data.kpi_names[step.kpi_evidence.argmax()]}")
        last_alarm, peak = step.t, max(peak, step.risk)
    elif opened is not None and step.t - last_alarm > HOLD:
        print(f"t={step.t:5d}  incident closed  duration {last_alarm - opened + 1} steps, peak risk {peak:.1f}")
        opened = None

print(f"\nprocessed {monitor.t} observations")
