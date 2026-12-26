"""Check an installed wheel: train and sample with small settings, outside the checkout.

    python smoke_wheel.py            # Identity and TVAE (core install)
    python smoke_wheel.py TabDiff    # the named models (install their extra first)
"""

import sys

import numpy as np
import pandas as pd

import stg
from stg import service
from stg.tableSynthesizer import TableSynthesizer

assert "site-packages" in stg.__file__, f"not an installed package: {stg.__file__}"

for name in service.MODELS:
    assert (service.CONFIG_DIR / f"default_{name}.json").is_file(), f"the wheel has no default settings for {name}"

rng = np.random.default_rng(0)
df = pd.DataFrame({
    "age": rng.normal(40, 10, 200),
    "income": rng.normal(5e4, 1e4, 200),
    "city": rng.choice(["LA", "NY", "SF"], 200),
})
for name in sys.argv[1:] or ["Identity", "TVAE"]:
    synthesizer = TableSynthesizer(name, config={"epochs": 2})
    synthesizer.fit(df, batch_size=32)
    out = synthesizer.sample(n=20, return_dataframe=True)
    assert len(out) == 20 and list(out.columns) == list(df.columns), (name, out)
    print(f"{name}: ok")
