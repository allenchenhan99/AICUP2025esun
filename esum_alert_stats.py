import argparse
import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # headless-safe
import matplotlib.pyplot as plt

"""
Outputs (all saved under ./stats by default):
1) stats/currency.csv
   - list of currencies present in training data (unique, alphabetical, UNK last)

2) stats/alert_acct_transaction_count.png
   - histogram of transaction counts per alert account (x starts at 1)

3) stats/alert_acct_amount.png
   - 20-bin histogram of txn_amt for alert-account transactions (raw amounts, no FX mapping)

4) stats/alert_acct_by_amount_bins.png
   - NEW: Using currency→TWD mapping, bucket transactions by amount (auto bin width),
     y-axis = number of DISTINCT alert accounts that appear in that amount range

5) stats/unk_summary.csv
   - counts of UNK in original training data for fields: is_self_txn, currency_type, channel_type
"""

def read_csvs(data_dir: str):
    tx_path = os.path.join(data_dir, 'acct_transaction.csv')
    al_path = os.path.join(data_dir, 'acct_alert.csv')

    if not os.path.isfile(tx_path):
        raise FileNotFoundError(f'Cannot find: {tx_path}')
    if not os.path.isfile(al_path):
        raise FileNotFoundError(f'Cannot find: {al_path}')

    df_txn = pd.read_csv(tx_path)
    df_alert = pd.read_csv(al_path)
    return df_txn, df_alert


def normalize_columns(df_txn: pd.DataFrame) -> pd.DataFrame:
    # to/from as string
    for col in ['from_acct', 'to_acct']:
        if col in df_txn.columns:
            df_txn[col] = df_txn[col].astype(str)
        else:
            df_txn[col] = ''

    # is_self_txn to Y/N/UNK
    if 'is_self_txn' in df_txn.columns:
        df_txn['is_self_txn'] = (
            df_txn['is_self_txn']
            .astype(str)
            .str.upper()
            .replace({'NAN': 'UNK', 'NONE': 'UNK'})
        )
        df_txn.loc[~df_txn['is_self_txn'].isin(['Y', 'N', 'UNK']), 'is_self_txn'] = 'UNK'
    else:
        df_txn['is_self_txn'] = 'UNK'

    # txn_amt numeric
    if 'txn_amt' in df_txn.columns:
        df_txn['txn_amt'] = pd.to_numeric(df_txn['txn_amt'], errors='coerce')
    else:
        df_txn['txn_amt'] = np.nan

    # currency_type normalized
    if 'currency_type' in df_txn.columns:
        df_txn['currency_type'] = df_txn['currency_type'].astype(str).str.strip()
        df_txn.loc[df_txn['currency_type'].isin(['nan', 'None', 'NONE', 'NaN']), 'currency_type'] = 'UNK'
    else:
        df_txn['currency_type'] = 'UNK'

    # channel_type normalized
    if 'channel_type' in df_txn.columns:
        df_txn['channel_type'] = df_txn['channel_type'].astype(str).str.strip()
        df_txn.loc[df_txn['channel_type'].isin(['nan', 'None', 'NONE', 'NaN', '']), 'channel_type'] = 'UNK'
    else:
        df_txn['channel_type'] = 'UNK'

    return df_txn


def get_alert_accounts(df_alert: pd.DataFrame) -> pd.Index:
    # Expect columns: acct, event_date (only acct is required here)
    if 'acct' not in df_alert.columns:
        for c in df_alert.columns:
            if c.lower() in ('account', 'acct_id', 'account_id'):
                df_alert = df_alert.rename(columns={c: 'acct'})
                break
    if 'acct' not in df_alert.columns:
        raise KeyError("acct_alert.csv must contain an 'acct' column")

    return pd.Index(df_alert['acct'].astype(str).unique())


def filter_alert_transactions(df_txn: pd.DataFrame, alert_accts: pd.Index) -> pd.DataFrame:
    mask = df_txn['from_acct'].isin(alert_accts) | df_txn['to_acct'].isin(alert_accts)
    return df_txn.loc[mask].copy()



def currency_csv(df_txn: pd.DataFrame, out_dir: str):
    currencies = (
        df_txn['currency_type']
        .dropna()
        .astype(str)
        .str.strip()
        .replace({'nan': 'UNK', 'None': 'UNK', 'NONE': 'UNK'})
        .unique()
    )
    currencies = sorted([c for c in currencies if c != 'UNK']) + (['UNK'] if 'UNK' in currencies else [])
    out_path = os.path.join(out_dir, 'currency.csv')
    pd.DataFrame({'currency_type': currencies}).to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f'Stored in: {out_path}')


def plot_alert_transaction_count(df_txn_alert: pd.DataFrame, alert_accts: pd.Index, out_dir: str):
    # Count number of transactions per alert account (as from or to)
    counts_from = df_txn_alert['from_acct'].value_counts()
    counts_to = df_txn_alert['to_acct'].value_counts()
    all_counts = counts_from.add(counts_to, fill_value=0).reindex(alert_accts, fill_value=0).astype(int)

    vc = all_counts.value_counts().sort_index()
    if 0 in vc.index:
        vc = vc.drop(index=0, errors='ignore')

    plt.figure()
    plt.bar(vc.index.astype(int), vc.values.astype(int))
    plt.xlabel('Number of transactions per alert account (>=1)')
    plt.ylabel('Number of alert accounts')
    plt.title('Distribution of transaction counts for alert accounts')
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'alert_acct_transaction_count.png')
    plt.savefig(out_path, dpi=180)
    plt.close()
    print(f'Stored in: {out_path}')


def plot_alert_amount_hist(df_txn_alert: pd.DataFrame, out_dir: str):
    # Raw txn_amt distribution for alert-account transactions (20 bins)
    amt = pd.to_numeric(df_txn_alert['txn_amt'], errors='coerce').dropna()

    plt.figure()
    plt.hist(amt, bins=20)
    plt.xlabel('txn_amt (raw)')
    plt.ylabel('Frequency')
    plt.title('Transaction amount distribution (alert-account transactions)')
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'alert_acct_amount.png')
    plt.savefig(out_path, dpi=180)
    plt.close()
    print(f'Stored in: {out_path}')


# In order to normalize the amount of training data
# first doing currency mapping
# then sum them up to check the total transaction amount in per alerted accounts
def plot_alert_acct_by_amount_bins(df_txn: pd.DataFrame, alert_accts: pd.Index, out_dir: str):
    """
    Equal-spacing version: only non-empty bins are plotted, with uniform spacing on x.
    x positions are 0..(k-1); tick labels show either bin index or amount ranges.
    """
    rate_map = {
        'AUD': 20.0, 'CAD': 22.0, 'CHF': 39.0, 'CNY': 4.5, 'EUR': 36.0, 'GBP': 42.0,
        'HKD': 4.0,  'JPY': 0.2,  'MXN': 1.7,  'NZD': 17.6, 'SEK': 3.3, 'SGD': 23.8,
        'THB': 0.95, 'TWD': 1.0,  'USD': 31.0, 'ZAR': 1.8
    }

    df = df_txn.copy()
    df['currency_type'] = df['currency_type'].astype(str).str.upper().str.strip()
    df['rate_twd'] = df['currency_type'].map(rate_map)
    df['txn_amt'] = pd.to_numeric(df['txn_amt'], errors='coerce')
    df = df.dropna(subset=['txn_amt', 'rate_twd'])
    if df.empty:
        print('Warning: No rows with valid txn_amt and mapped currency; skip alert_acct_by_amount_bins.png')
        return

    df['amt_twd'] = df['txn_amt'] * df['rate_twd']

    mask_alert = df['from_acct'].isin(alert_accts) | df['to_acct'].isin(alert_accts)
    df_alert = df.loc[mask_alert, ['from_acct', 'to_acct', 'amt_twd']]
    if df_alert.empty:
        print('Warning: No alert-account transactions after mapping; skip alert_acct_by_amount_bins.png')
        return

    amounts = df_alert['amt_twd'].values
    unique_vals = np.unique(amounts[~np.isnan(amounts)])
    if unique_vals.size < 2:
        bins_edges = np.histogram_bin_edges(amounts, bins=10)
    else:
        try:
            bins_edges = np.histogram_bin_edges(amounts, bins='fd')
            if len(bins_edges) - 1 < 10:
                bins_edges = np.histogram_bin_edges(amounts, bins=20)
            elif len(bins_edges) - 1 > 50:
                bins_edges = np.histogram_bin_edges(amounts, bins=50)
        except Exception:
            bins_edges = np.histogram_bin_edges(amounts, bins=20)

    bin_idx = np.digitize(df_alert['amt_twd'].values, bins_edges, right=False)
    df_alert = df_alert.assign(bin_idx=bin_idx)

    pairs_from = df_alert[['from_acct', 'bin_idx']].rename(columns={'from_acct': 'acct'})
    pairs_to   = df_alert[['to_acct', 'bin_idx']].rename(columns={'to_acct': 'acct'})
    pairs = pd.concat([pairs_from, pairs_to], axis=0, ignore_index=True)
    pairs = pairs[pairs['acct'].astype(str).isin(alert_accts.astype(str))]

    distinct_counts = (
        pairs.drop_duplicates(subset=['acct', 'bin_idx'])
             .groupby('bin_idx')['acct'].nunique()
    )

    # Keep only non-empty bins
    nonzero_bins = sorted([int(k) for k, v in distinct_counts.items() if v > 0])
    if not nonzero_bins:
        print('Warning: No non-empty bins; skip alert_acct_by_amount_bins.png')
        return

    # Equal spacing
    xs_bins = nonzero_bins
    ys = [int(distinct_counts.get(i, 0)) for i in xs_bins]
    x_positions = list(range(len(xs_bins)))  # 0..k-1, equally spaced

    label_mode = 'range'  # change to 'range' to show monetary ranges instead of indices
    if label_mode == 'range':
        labels = []
        for i in xs_bins:
            if 1 <= i <= len(bins_edges) - 1:
                left = bins_edges[i - 1]
                right = bins_edges[i]
                labels.append(f"{left:,.0f}-{right:,.0f}")
            else:
                labels.append(str(i))
        x_label = 'Amount in TWD (binned ranges)'
    else:
        labels = [str(i) for i in xs_bins]
        x_label = 'Amount bins (index)'

    plt.figure()
    plt.bar(x_positions, ys)  # equal spacing because x is 0..k-1
    plt.xlabel(x_label)
    plt.ylabel('Number of distinct alert accounts')
    plt.title('Alert accounts by transaction amount bins (non-empty bins; equal spacing)')
    # Tick labels at equal-spaced positions
    # Avoid overcrowding if too many bars
    if len(x_positions) <= 40:
        plt.xticks(x_positions, labels, rotation=45 if label_mode == 'range' else 0, ha='right' if label_mode == 'range' else 'center', fontsize=8)
    else:
        plt.xticks(x_positions)  # let them be numeric positions
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'alert_acct_by_amount_bins2.png')
    plt.savefig(out_path, dpi=180)
    plt.close()
    print(f'Stored in: {out_path}')


def write_unk_summary(df_txn: pd.DataFrame, out_dir: str):
    """
    Summarize counts of UNK in original training data:
    - is_self_txn
    - currency_type
    - channel_type
    """
    rows = []
    for col in ['is_self_txn', 'currency_type', 'channel_type']:
        total = df_txn[col].shape[0]
        unk_count = int((df_txn[col].astype(str) == 'UNK').sum())
        pct = (unk_count / total * 100.0) if total > 0 else 0.0
        rows.append({'field': col, 'unk_count': unk_count, 'total': total, 'unk_pct': round(pct, 4)})
    out_path = os.path.join(out_dir, 'unk_summary.csv')
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f'Stored in: {out_path}')



def main():
    args = parse_arguments()
    os.makedirs(args.out_dir, exist_ok=True)

    df_txn, df_alert = read_csvs(args.data_dir)
    df_txn = normalize_columns(df_txn)
    alert_accts = get_alert_accounts(df_alert)

    # print all currency type (from full training data)
    currency_csv(df_txn, args.out_dir)

    # Filter alert-account transactions
    df_txn_alert = filter_alert_transactions(df_txn, alert_accts)

    plot_alert_transaction_count(df_txn_alert, alert_accts, args.out_dir)
    plot_alert_amount_hist(df_txn_alert, args.out_dir)
    plot_alert_acct_by_amount_bins(df_txn, alert_accts, args.out_dir)

    # numbers of Nan(UNK) in is_self_txn,currency_type,channel_type
    write_unk_summary(df_txn, args.out_dir)

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=str, default='./dataset', help='Directory containing acct_transaction.csv and acct_alert.csv')
    parser.add_argument('--out-dir', type=str, default='./stats', help='Directory to write outputs (png, csv). Defaults to ./stats')
    return parser.parse_args()

if __name__ == '__main__':
    main()