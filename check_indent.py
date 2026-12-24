from pathlib import Path
p=Path('structxai_ablation.py')
text=p.read_text(encoding='utf-8', errors='replace')
lines=text.splitlines()
start=None
for i,l in enumerate(lines, start=1):
    if l.startswith('def run_ablation('):
        start=i
        break
if not start:
    print('run_ablation not found')
    raise SystemExit(0)
end=None
for j in range(start, len(lines)):
    if lines[j].startswith('def main('):
        end=j+1
        break
if not end:
    end=len(lines)
print('run_ablation lines:', start, end)
for i in range(start+1, end):
    l=lines[i-1]
    if l.strip() and not l.startswith(' '):
        print(i, l)
