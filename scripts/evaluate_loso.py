"""Leave-one-PERSON-out evaluation of LightGBM sleep staging on Sleep-EDF (ST subset).

Recordings ST70{ss}{n}: ss = person, n = night. Both nights of a person are held out
together, hyperparameters are fixed (no tuning on the test person), and every
context feature is computed within a single night.

    python scripts/evaluate_loso.py            # writes results/*.csv and results/*.png
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
BANDS = ['delta', 'theta', 'alpha', 'beta']
STAGES = ['Wake', 'N1', 'N2', 'N3', 'REM']


def build_features(df):
    '''Adds log/normalised bandpower, ratios, entropy and +-3 epoch context, per night.'''
    df = df.copy()
    df['person'] = df.subject_id // 10
    # 14 Wake epochs (nights 7051, 7052, 7151, 7172) have exactly zero power in every band: signal
    # dropout. log10(0) = -inf would make the per-night std NaN and wipe out every normalised and
    # context feature for those four whole nights. Treat them as missing instead; the epochs stay in
    # the evaluation with their expert labels, and LightGBM handles the NaNs.
    df[BANDS] = df[BANDS].mask(df[BANDS] <= 0)
    g = df.groupby('subject_id')
    for b in BANDS:
        df[f'l_{b}'] = np.log10(df[b])
        df[f'z_{b}'] = (df[f'l_{b}'] - g[f'l_{b}'].transform('median')) / g[f'l_{b}'].transform('std')
    L, Z = [f'l_{b}' for b in BANDS], [f'z_{b}' for b in BANDS]
    p = df[BANDS].div(df[BANDS].sum(1), axis=0)
    df['entropy'] = -(p * np.log(p.clip(lower=1e-30))).sum(1, min_count=1)
    R = ['entropy']
    for a, c in [('alpha', 'theta'), ('alpha', 'delta'), ('beta', 'alpha'), ('theta', 'beta'), ('beta', 'delta')]:
        df[f'r_{a}_{c}'] = df[f'l_{a}'] - df[f'l_{c}']; R.append(f'r_{a}_{c}')
    CTX = []
    for k in [1, 2, 3, -1, -2, -3]:  # past and future epochs: offline (whole-night) scoring
        for c in Z:
            df[f'{c}_s{k}'] = g[c].shift(k); CTX.append(f'{c}_s{k}')
    for w in [5, 11]:
        for c in Z:
            roll = g[c].rolling(w, center=True, min_periods=1)
            df[f'{c}_m{w}'] = roll.mean().droplevel(0); CTX.append(f'{c}_m{w}')
            df[f'{c}_sd{w}'] = roll.std().droplevel(0); CTX.append(f'{c}_sd{w}')
    time = ['time_index', 'norm_time']
    sets = {
        'A  log bandpower (4 bands)': L,
        'B  + per-night normalisation': L + Z + R,
        'C  + neighbouring epochs (+-3)': L + Z + R + CTX,
        'D  + time of night': L + Z + R + CTX + time,
        'E  + label-derived cycle (leaky)': L + Z + R + CTX + time + ['cycle'],
    }
    return df, sets


def loso(df, feats, target):
    '''Out-of-fold predictions, one fold per person.'''
    pred = pd.Series(index=df.index, dtype=object)
    for person in sorted(df.person.unique()):
        test = df.person == person
        m = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                           class_weight='balanced', verbose=-1, random_state=10)
        m.fit(df.loc[~test, feats], df.loc[~test, target])
        pred[test] = m.predict(df.loc[test, feats])
    return pred


def summarise(df, target, pred, name):
    yt = df[target]
    labels = sorted(yt.unique())
    per_person = [cohen_kappa_score(yt[df.person == p], pred[df.person == p]) for p in sorted(df.person.unique())]
    row = dict(task='5-class' if target == 'label' else 'REM vs rest', features=name,
               accuracy=accuracy_score(yt, pred), kappa=cohen_kappa_score(yt, pred),
               macro_f1=f1_score(yt, pred, average='macro'),
               kappa_per_person_mean=np.mean(per_person), kappa_per_person_sd=np.std(per_person))
    row.update({f'f1_{c}': f for c, f in zip(labels, f1_score(yt, pred, average=None, labels=labels))})
    return row


def plot(df, pred, results, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    INK, INK2, MUTED, GRID, BASE, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
    BLUE = '#2a78d6'
    plt.rcParams.update({'font.size': 11, 'axes.edgecolor': BASE, 'axes.labelcolor': INK2,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'text.color': INK,
                         'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF})

    def clean(ax):
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)

    # 1. Ablation: kappa per feature set (5-class)
    r = results[results.task == '5-class']
    fig, ax = plt.subplots(figsize=(8, 3.4))
    colors = [MUTED if 'leaky' in f else BLUE for f in r.features]
    y = np.arange(len(r))[::-1]
    ax.barh(y, r.kappa, color=colors, height=0.55)
    for yi, k, a in zip(y, r.kappa, r.accuracy):
        ax.text(k + 0.01, yi, f'κ {k:.2f}  ·  acc {a:.0%}', va='center', fontsize=10, color=INK2)
    ax.set_yticks(y, r.features)
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Cohen's κ (leave-one-person-out, 22 people)")
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    clean(ax); ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0, colors=INK2)
    fig.suptitle('5-class κ by feature set (grey: leaky feature, excluded from headline)',
                 x=0.01, ha='left', fontsize=12)
    fig.tight_layout(); fig.savefig(out / 'ablation_kappa.png', dpi=160); plt.close(fig)

    # 2. Hypnogram for the median-kappa person, night 1
    k = {p: cohen_kappa_score(df.label[df.person == p], pred[df.person == p]) for p in df.person.unique()}
    med = sorted(k, key=k.get)[len(k) // 2]
    night = df[(df.person == med)].subject_id.min()
    m = df.subject_id == night
    clin = ['N3', 'N2', 'N1', 'REM', 'Wake']  # clinical hypnogram order: Wake on top, N3 at bottom
    order = {s: i for i, s in enumerate(clin)}
    hours = np.arange(m.sum()) * 30 / 3600
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True)
    for ax, seq, name, c in [(axes[0], df.label[m], 'Expert hypnogram', INK2),
                             (axes[1], pred[m], 'Model (never saw this person)', BLUE)]:
        ax.step(hours, seq.map(order), where='post', color=c, lw=1.4)
        ax.set_yticks(range(5), clin); ax.set_ylim(-0.5, 4.5)
        ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_title(name, loc='left', fontsize=11, color=INK2); clean(ax)
    axes[1].set_xlabel('Hours since recording start')
    acc = (df.label[m] == pred[m]).mean()
    fig.suptitle(f'Recording ST{night}: median person by κ ({k[med]:.2f}), {acc:.0%} epoch agreement',
                 x=0.01, ha='left', fontsize=12)
    fig.tight_layout(); fig.savefig(out / 'hypnogram.png', dpi=160); plt.close(fig)

    # 3. Row-normalised confusion matrix
    cm = confusion_matrix(df.label, pred, labels=STAGES, normalize='true')
    cmap = LinearSegmentedColormap.from_list('blue', ['#fcfcfb', '#cde2fb', '#86b6ef', '#2a78d6', '#184f95', '#0d366b'])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f'{cm[i, j]:.0%}', ha='center', va='center', fontsize=10,
                    color='#ffffff' if cm[i, j] > 0.5 else INK)
    ax.set_xticks(range(5), STAGES); ax.set_yticks(range(5), STAGES)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Expert label')
    ax.tick_params(length=0, colors=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title('Recall per stage (rows sum to 100%)', loc='left', fontsize=11)
    fig.tight_layout(); fig.savefig(out / 'confusion_matrix.png', dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=ROOT / 'data' / 'eeg_hypno.csv', type=Path)
    ap.add_argument('--out', default=ROOT / 'results', type=Path)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)

    df, sets = build_features(pd.read_csv(args.data))
    assert df.person.nunique() == 22 and (df.groupby('person').subject_id.nunique() <= 2).all()
    num = df[sets['E  + label-derived cycle (leaky)']]
    assert not np.isinf(num).any().any(), 'infinite feature values'
    assert num.isna().mean().max() < 0.01, 'a feature is mostly missing'

    rows, best = [], None
    for target in ['label', 'binary_label']:
        for name, feats in sets.items():
            pred = loso(df, feats, target)
            rows.append(summarise(df, target, pred, name))
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
            if target == 'label' and name.startswith('D'):
                best = pred
    for target, majority in [('label', 'N2'), ('binary_label', 'NREM')]:
        rows.append(dict(task='5-class' if target == 'label' else 'REM vs rest',
                         features='majority-class baseline',
                         accuracy=(df[target] == majority).mean(), kappa=0.0))

    results = pd.DataFrame(rows)
    results.to_csv(args.out / 'loso_results.csv', index=False, float_format='%.4f')
    df.assign(pred=best)[['subject_id', 'person', 'time_index', 'label', 'pred']].to_csv(
        args.out / 'oof_predictions_D.csv', index=False)
    plot(df, best, results[results.features != 'majority-class baseline'], args.out)
    print(f'Saved results to {args.out}')


if __name__ == '__main__':
    main()
