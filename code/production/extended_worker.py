from pathlib import Path
import hashlib
p=Path(__file__).resolve().parent/'fit_worker.py'
s=p.read_text()
old='[(2000,.97),(4000,.99),(6000,.995)]'
assert s.count(old)==1
s=s.replace(old,'[(2000,.97),(4000,.99),(6000,.995),(8000,.995),(12000,.995)]')
exec(compile(s,str(p),'exec'),dict(__name__='__main__',__file__=str(p)))
