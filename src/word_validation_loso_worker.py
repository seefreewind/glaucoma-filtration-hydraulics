"""Run the independent ablation LOSO stage with isolated checkpoint files."""
from src import word_validation_run as run
parent=run.O;run.O=parent/'ablation_loso_worker';run.O.mkdir(exist_ok=True)
res=run.loso('ablation',run.prepare_gate2b_data())
run.dump(parent/'loso_ablation.json',res)
print('ABLATION LOSO WORKER COMPLETED',flush=True)
