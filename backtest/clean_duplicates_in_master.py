import pandas as pd
df = pd.read_csv('master_trades.csv')
before = len(df)
df = df.drop_duplicates(subset=['symbol','date','entry_time'], keep='last')
df.to_csv('master_trades.csv', index=False)
print(f"Cleaned: {before} → {len(df)} unique trades")