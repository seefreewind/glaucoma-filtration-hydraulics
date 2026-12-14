"""Independent sensitivity stage with disjoint files and atomic publication."""
from pathlib import Path
import json,shutil
import arviz as az
from src import word_validation_run as run
parent=run.O
run.O=parent/'sensitivity_worker';run.O.mkdir(exist_ok=True)
results=run.sensitivity(run.prepare_gate2b_data(),az.from_netcdf('outputs/gate3a/best_gate3a_idata.nc'))
# Publishing the final summary lets the sequential runner reuse the finished stage.
# Fit files stay in the worker directory so no in-progress MCMC output is shared.
run.dump(parent/'sensitivity.json',results)
print('SENSITIVITY WORKER COMPLETED',flush=True)
