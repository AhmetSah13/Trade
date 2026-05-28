from pathlib import Path

# Tum data klasorunu tara
data_path = Path('data')
print('data/ altindaki tum csv dosyalari:')
all_csvs = list(data_path.rglob('*.csv'))
print(f'Toplam: {len(all_csvs)}')
for f in all_csvs[:20]:
    print(f'  {f}')

print()
# Tum klasorler
print('data/ altindaki klasorler:')
for d in sorted(data_path.rglob('*')):
    if d.is_dir():
        csv_count = len(list(d.glob('*.csv')))
        print(f'  {d} ({csv_count} csv)')

