import numpy as np
import pandas as pd
import pytest

from cares import minmax_scale
from cares.synthetic import make_telemetry


@pytest.fixture(scope="session")
def telemetry():
    d = make_telemetry(n_train=5000, n_test=3000, n_faults=6, seed=1)
    tr, te = minmax_scale(d.train, d.test)
    return d, pd.DataFrame(tr, columns=d.kpi_names), pd.DataFrame(te, columns=d.kpi_names)


@pytest.fixture(scope="session")
def fitted(telemetry):
    from cares import CARES
    _, tr, _ = telemetry
    return CARES().fit(tr)


def fault_starts(label):
    return np.where(np.diff(np.r_[0, label]) == 1)[0]
