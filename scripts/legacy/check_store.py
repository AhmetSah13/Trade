from pathlib import Path

data_dir = Path('data/market_data')
if not data_dir.exists():
    # Alternatif klasorler dene
    for candidate in ['data', 'market_data', 'data/stocks']:
        p = Path(candidate)
        if p.exists():
            csvs = list(p.glob('*.csv'))
            print(f'{p}: {len(csvs)} csv dosyasi')
else:
    files = list(data_dir.glob('*.csv'))
    print(f'data/market_data: {len(files)} ticker')
    print(f'Ilk 10: {[f.stem for f in files[:10]]}')
    print(f'Son 10: {[f.stem for f in files[-10:]]}')

# SP500 listesi
sp500 = Path('data/tickers_sp500.txt')
if sp500.exists():
    tickers = [l.strip() for l in sp500.read_text().splitlines() if l.strip() and not l.startswith('#')]
    print(f'SP500 listesi: {len(tickers)} ticker')
    if data_dir.exists():
        mevcut = [t for t in tickers if (data_dir / f'{t}.csv').exists()]
        print(f'Store da mevcut: {len(mevcut)}')
        print(f'Eksik: {len(tickers)-len(mevcut)}')

