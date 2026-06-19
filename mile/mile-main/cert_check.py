import pandas as pd
import re
from pathlib import Path

# Load dataset from data/ folder
root = Path(__file__).resolve().parent
data_dir = root / 'data'

email_regex = re.compile(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')
attendance = {}

for path in sorted(data_dir.glob('Day_*_*.csv'), key=lambda p: int(p.name.split('_')[1]) if p.name.split('_')[1].isdigit() else 0):
    df = pd.read_csv(path)
    email_col = 'Email' if 'Email' in df.columns else next((c for c in df.columns if 'email' in c.lower()), None)
    # Prefer participant duration when available (Duration (minutes).1 from Zoom export)
    dur_col = 'Duration (minutes).1' if 'Duration (minutes).1' in df.columns else next((c for c in df.columns if 'duration' in c.lower()), None)
    if email_col is None or dur_col is None:
        continue
    df = df[[email_col, dur_col]].dropna()
    df.columns = ['Email', 'Duration']
    df['Email'] = df['Email'].astype(str).str.strip().str.lower()
    df = df[df['Email'].apply(lambda v: bool(email_regex.match(v)))]
    df['Duration'] = pd.to_numeric(df['Duration'], errors='coerce')
    df = df.dropna(subset=['Duration'])
    df = df[(df['Duration'] >= 0) & (df['Duration'] <= 120)]
    daily = df.groupby('Email')['Duration'].sum().clip(upper=120)
    present = set(daily[daily >= 60].index)
    for email in present:
        attendance[email] = attendance.get(email, 0) + 1

rows = sorted(
    [(email, count, count / 40 * 100, 'Certified' if count >= 32 else 'Not Certified') for email, count in attendance.items()],
    key=lambda x: (-x[1], x[0])
)

print('Total students', len(rows))
print('Certified count', sum(1 for r in rows if r[3] == 'Certified'))
print('Not certified count', sum(1 for r in rows if r[3] == 'Not Certified'))
print('--- Certified students ---')
for email, count, pct, status in rows:
    if status == 'Certified':
        print(f'{email} | Present:{count} | {pct:.1f}%')
