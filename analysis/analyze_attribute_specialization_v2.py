#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

COLOR_WORDS = {
    'black','white','red','blue','green','yellow','brown','silver','gray','grey',
    'orange','pink','purple','gold','golden','beige','tan','cyan','turquoise','navy','cream'
}
MATERIAL_TEXTURE_WORDS = {
    'wood','wooden','metal','metallic','steel','leather','glass','plastic','ceramic',
    'porcelain','fabric','cloth','cotton','wool','rubber','stone','paper','cardboard',
    'furry','fuzzy','soft','smooth','rough','shiny','glossy','matte','transparent',
    'striped','spotted','patterned','textured','woven','rusty'
}
STRUCTURE_WORDS = {
    'round','rounded','circular','circle','square','rectangular','rectangle','triangular',
    'triangle','oval','curved','straight','pointed','long','short','wide','narrow','tall',
    'thin','thick','handle','strap','wheel','wheels','wing','wings','leg','legs','arm','arms',
    'stem','cap','lid','screen','keyboard','lens','frame','door','window','windows','seat',
    'seats','tail','head','body','base','top','bottom','edge','edges','contour','shape','outline'
}
APPEARANCE_WORDS = COLOR_WORDS | MATERIAL_TEXTURE_WORDS


def norm(s):
    return re.sub(r'[^a-z0-9]+', '_', str(s).strip().lower()).strip('_')


def find_col(df, names):
    m = {norm(c): c for c in df.columns}
    for n in names:
        if norm(n) in m:
            return m[norm(n)]
    return None


def detect_cols(df):
    return {
        'delta_raw': find_col(df, ['delta_raw','raw_margin','margin_raw','raw_specialization_margin','raw_view_margin']),
        'delta_sketch': find_col(df, ['delta_sketch','sketch_margin','margin_sketch','sketch_specialization_margin','sketch_view_margin']),
        'ss': find_col(df, ['s_ss','ss','sketch_sketch','sim_sketch_sketch','sketch_to_sketch','eeg_sketch_to_img_sketch']),
        'sr': find_col(df, ['s_sr','sr','sketch_raw','sim_sketch_raw','sketch_to_raw','eeg_sketch_to_img_raw']),
        'rs': find_col(df, ['s_rs','rs','raw_sketch','sim_raw_sketch','raw_to_sketch','eeg_raw_to_img_sketch']),
        'rr': find_col(df, ['s_rr','rr','raw_raw','sim_raw_raw','raw_to_raw','eeg_raw_to_img_raw']),
        'image': find_col(df, ['image','image_name','image_id','image_path','ground truth image','ground_truth_image','img','img_path']),
        'caption': find_col(df, ['reference_caption','expected_caption','caption','reference description','reference_description','caption_raw']),
        'category': find_col(df, ['category','label_string','class_name','class','label','object','reference_object','expected_object']),
    }


def clean_caption(x):
    if pd.isna(x):
        return ''
    x = str(x).replace('<s>', ' ').replace('</s>', ' ')
    return re.sub(r'\s+', ' ', x).strip()


def image_stem(x):
    if pd.isna(x):
        return None
    name = str(x).replace('\\','/').split('/')[-1]
    return re.sub(r'\.(jpg|jpeg|png|bmp|webp)$', '', name, flags=re.I)


def category_from_image(x):
    if pd.isna(x):
        return None
    s = str(x).replace('\\','/')
    parts = [p for p in s.split('/') if p]
    if len(parts) >= 2:
        return parts[-2]
    stem = image_stem(x)
    return stem.split('_')[0] if stem and '_' in stem else None


def load_caption(image_value, image_root):
    stem = image_stem(image_value)
    if not stem:
        return ''
    folder = stem.split('_')[0]
    for p in [Path(image_root)/folder/f'{stem}_caption.txt', Path(image_root)/folder/f'{stem}.txt']:
        if p.exists():
            lines = p.read_text(encoding='utf-8', errors='ignore').splitlines()
            return clean_caption(lines[0]) if lines else ''
    return ''


def words(text):
    return re.findall(r'[a-z]+(?:-[a-z]+)?', clean_caption(text).lower())


def count_kw(text, lexicon):
    return sum(w in lexicon for w in words(text))


def annotate_caption(text):
    c = count_kw(text, COLOR_WORDS)
    m = count_kw(text, MATERIAL_TEXTURE_WORDS)
    a = count_kw(text, APPEARANCE_WORDS)
    s = count_kw(text, STRUCTURE_WORDS)
    return pd.Series({
        'color_count': c,
        'material_texture_count': m,
        'appearance_count': a,
        'structure_count': s,
        'color_rich': c >= 1,
        'material_texture_rich': m >= 1,
        'appearance_rich': a >= 1,
        'appearance_rich_2plus': a >= 2,
        'structure_rich': s >= 1,
    })


def bootstrap_diff(x1, x0, n=10000, seed=20260926):
    x1 = np.asarray(x1, float); x1 = x1[np.isfinite(x1)]
    x0 = np.asarray(x0, float); x0 = x0[np.isfinite(x0)]
    rng = np.random.default_rng(seed)
    vals = np.empty(n)
    for i in range(n):
        vals[i] = rng.choice(x1, len(x1), True).mean() - rng.choice(x0, len(x0), True).mean()
    d = x1.mean() - x0.mean()
    return d, np.quantile(vals, .025), np.quantile(vals, .975)


def perm_p(values, group, n=10000, seed=20260926):
    values = np.asarray(values, float)
    group = np.asarray(group, bool)
    ok = np.isfinite(values)
    values, group = values[ok], group[ok]
    obs = values[group].mean() - values[~group].mean()
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n):
        gp = rng.permutation(group)
        d = values[gp].mean() - values[~gp].mean()
        ge += abs(d) >= abs(obs)
    return (ge + 1) / (n + 1)


def strat_perm_p(values, group, strata, n=10000, seed=20260926):
    values = np.asarray(values, float)
    group = np.asarray(group, bool)
    strata = np.asarray(strata, object)
    ok = np.isfinite(values) & pd.notna(strata)
    values, group, strata = values[ok], group[ok], strata[ok]

    useful = []
    for s in pd.unique(strata):
        idx = np.where(strata == s)[0]
        if group[idx].any() and (~group[idx]).any():
            useful.extend(idx.tolist())
    if len(useful) < 4:
        return np.nan, 0

    useful = np.asarray(useful)
    v, g, st = values[useful], group[useful], strata[useful]
    obs = v[g].mean() - v[~g].mean()
    groups = [np.where(st == s)[0] for s in pd.unique(st)]
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n):
        gp = g.copy()
        for idx in groups:
            gp[idx] = rng.permutation(gp[idx])
        d = v[gp].mean() - v[~gp].mean()
        ge += abs(d) >= abs(obs)
    return (ge + 1) / (n + 1), len(groups)


def summarize(df, flag, margin, n_boot, n_perm, seed):
    g = df[flag].astype(bool).to_numpy()
    v = pd.to_numeric(df[margin], errors='coerce').to_numpy(float)
    x1, x0 = v[g], v[~g]
    x1, x0 = x1[np.isfinite(x1)], x0[np.isfinite(x0)]
    d, lo, hi = bootstrap_diff(x1, x0, n_boot, seed)
    p = perm_p(v, g, n_perm, seed)
    ps, ns = strat_perm_p(v, g, df['_category'].to_numpy(), n_perm, seed)
    return {
        'flag': flag, 'margin': margin,
        'n_rich': len(x1), 'n_nonrich': len(x0),
        'mean_rich': x1.mean(), 'mean_nonrich': x0.mean(),
        'median_rich': np.median(x1), 'median_nonrich': np.median(x0),
        'diff_rich_minus_nonrich': d,
        'ci95_low': lo, 'ci95_high': hi,
        'perm_p': p,
        'category_stratified_perm_p': ps,
        'n_informative_categories': ns,
    }



def validate_row_order_with_categories(alignment_df, pred_df):
    """
    Validate that two same-length test files are very likely in the same order.

    We compare alignment_df.true_label against a semantic category proxy from
    pred_df (Expected Object / Reference Object, or the parent/stem of the
    ground-truth image). If row order is correct, each numeric EEG true_label
    should map almost exclusively to one semantic category.

    Returns:
        (purity, n_true_labels, n_pred_categories, category_series)
    """
    if 'true_label' not in alignment_df.columns:
        return np.nan, 0, 0, None

    pobj = find_col(
        pred_df,
        ['expected object', 'expected_object', 'reference object',
         'reference_object', 'ground truth object', 'ground_truth_object',
         'category', 'class_name', 'label_string']
    )
    pimg = find_col(
        pred_df,
        ['ground truth image', 'ground_truth_image', 'image',
         'image_name', 'image_path']
    )

    if pobj is not None:
        cat = pred_df[pobj].astype(str).str.strip().str.lower()
    elif pimg is not None:
        cat = pred_df[pimg].map(category_from_image).astype(str)
    else:
        return np.nan, 0, 0, None

    tmp = pd.DataFrame({
        'true_label': alignment_df['true_label'].to_numpy(),
        'pred_category_proxy': cat.to_numpy()
    })
    tab = pd.crosstab(tmp['true_label'], tmp['pred_category_proxy'])

    if tab.empty:
        return np.nan, 0, 0, cat

    purity = float(tab.max(axis=1).sum() / len(tmp))
    return purity, int(tab.shape[0]), int(tab.shape[1]), cat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--alignment_csv', required=True)
    ap.add_argument('--image_root', default=None)
    ap.add_argument('--pred_csv', default=None, help='Optional inference CSV containing Expected Caption')
    ap.add_argument('--allow_row_order', action='store_true', help='Explicitly allow row-order caption merge when lengths match')
    ap.add_argument('--output_dir', default='attribute_specialization_results')
    ap.add_argument('--n_boot', type=int, default=10000)
    ap.add_argument('--n_perm', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=20260926)
    args = ap.parse_args()

    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.alignment_csv)
    cols = detect_cols(df)
    print('[INFO] rows:', len(df))
    print('[INFO] columns:', df.columns.tolist())
    print('[INFO] detected:', cols)

    if cols['delta_raw']:
        df['delta_raw'] = pd.to_numeric(df[cols['delta_raw']], errors='coerce')
    elif cols['rr'] and cols['rs']:
        df['delta_raw'] = pd.to_numeric(df[cols['rr']], errors='coerce') - pd.to_numeric(df[cols['rs']], errors='coerce')
    else:
        raise RuntimeError('Cannot compute delta_raw. Need raw margin or rr+rs columns.')

    if cols['delta_sketch']:
        df['delta_sketch'] = pd.to_numeric(df[cols['delta_sketch']], errors='coerce')
    elif cols['ss'] and cols['sr']:
        df['delta_sketch'] = pd.to_numeric(df[cols['ss']], errors='coerce') - pd.to_numeric(df[cols['sr']], errors='coerce')
    else:
        raise RuntimeError('Cannot compute delta_sketch. Need sketch margin or ss+sr columns.')

    if cols['category']:
        df['_category'] = df[cols['category']].astype(str)
    elif 'true_label' in df.columns:
        # IMPORTANT: use the ground-truth numeric class label as the
        # category stratum. This makes the category-stratified permutation
        # test valid even when branch_alignment_per_sample.csv contains
        # no image path / category name.
        df['_category'] = df['true_label'].astype(str)
    elif cols['image']:
        df['_category'] = df[cols['image']].map(category_from_image)
    else:
        df['_category'] = 'unknown'

    if cols['caption']:
        df['reference_caption'] = df[cols['caption']].map(clean_caption)
    elif args.image_root and cols['image']:
        df['reference_caption'] = df[cols['image']].map(lambda x: load_caption(x, args.image_root))
    elif args.pred_csv:
        pred = pd.read_csv(args.pred_csv)
        pcap = find_col(pred, ['expected caption','expected_caption','reference caption','reference_caption','caption'])
        pimg = find_col(pred, ['ground truth image','ground_truth_image','image','image_name','image_path'])
        if pcap is None:
            raise RuntimeError(f'No Expected/Reference Caption column in {args.pred_csv}; columns={pred.columns.tolist()}')

        if cols['image'] and pimg:
            # Best case: merge by image identity.
            left = df[cols['image']].map(image_stem)
            right = pred[pimg].map(image_stem)
            lookup = pd.Series(pred[pcap].map(clean_caption).values, index=right).to_dict()
            df['reference_caption'] = left.map(lookup).fillna('')

        elif len(pred) == len(df):
            # Alignment CSV has no image path. Validate row order before merging.
            purity, nlab, ncat, pred_cat = validate_row_order_with_categories(df, pred)
            print(
                f'[INFO] row-order validation: purity={purity:.6f}, '
                f'true_labels={nlab}, semantic_categories={ncat}'
                if np.isfinite(purity)
                else '[INFO] row-order validation: no semantic category proxy available'
            )

            # Extremely high purity means numeric true_label maps almost
            # deterministically to a semantic category in the prediction CSV.
            if np.isfinite(purity) and purity >= 0.98:
                print('[INFO] Row order accepted automatically (category-mapping purity >= 0.98).')
                df['reference_caption'] = pred[pcap].map(clean_caption).to_numpy()
            elif args.allow_row_order:
                print(
                    '[WARNING] Using explicit --allow_row_order merge without '
                    'strong automatic category validation. Make sure both files '
                    'come from the identical test-loader ordering.'
                )
                df['reference_caption'] = pred[pcap].map(clean_caption).to_numpy()
            else:
                raise RuntimeError(
                    'Same number of rows, but row order could not be validated '
                    'with category purity >= 0.98. Inspect the prediction CSV or '
                    'pass --allow_row_order only after manually verifying order.'
                )
        else:
            raise RuntimeError(
                f'Cannot merge pred_csv safely: alignment rows={len(df)}, '
                f'prediction rows={len(pred)}.'
            )
    else:
        raise RuntimeError('Need captions: caption column, or --image_root+image column, or --pred_csv.')

    ncap = (df['reference_caption'].str.len() > 0).sum()
    print(f'[INFO] captions found: {ncap}/{len(df)}')
    if ncap < 0.90 * len(df):
        raise RuntimeError('Less than 90% captions found; stop to avoid biased analysis.')

    attrs = df['reference_caption'].apply(annotate_caption)
    df = pd.concat([df, attrs], axis=1)

    tests = [
        ('appearance_rich', 'delta_raw'),
        ('color_rich', 'delta_raw'),
        ('material_texture_rich', 'delta_raw'),
        ('appearance_rich_2plus', 'delta_raw'),
        ('structure_rich', 'delta_sketch'),
    ]
    rows = [summarize(df, f, m, args.n_boot, args.n_perm, args.seed+i) for i,(f,m) in enumerate(tests)]
    summary = pd.DataFrame(rows)

    dose = []
    for name, mask in [('0', df.appearance_count==0), ('1', df.appearance_count==1), ('2+', df.appearance_count>=2)]:
        x = pd.to_numeric(df.loc[mask, 'delta_raw'], errors='coerce').dropna()
        dose.append({'appearance_keyword_count': name, 'n': len(x), 'mean_delta_raw': x.mean(), 'median_delta_raw': x.median(), 'std_delta_raw': x.std(ddof=1)})
    dose = pd.DataFrame(dose)

    df.to_csv(out/'attribute_specialization_per_sample.csv', index=False)
    summary.to_csv(out/'attribute_specialization_summary.csv', index=False)
    dose.to_csv(out/'appearance_keyword_dose_response.csv', index=False)

    payload = {
        'n_samples': len(df), 'n_with_caption': int(ncap),
        'summary': summary.replace({np.nan: None}).to_dict('records'),
        'dose_response': dose.replace({np.nan: None}).to_dict('records'),
        'note': 'Caption-defined attributes are a proxy based on GPT-generated reference captions, not human attribute annotations.'
    }
    (out/'attribute_specialization_summary.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')

    # Plot 1: rich vs non-rich means
    primary = summary.iloc[[0,1,2,4]]
    labels = ['Appearance→Raw','Color→Raw','Material/texture→Raw','Structure→Sketch']
    x = np.arange(len(labels)); w=.34
    fig, ax = plt.subplots(figsize=(8.8,4.5))
    ax.bar(x-w/2, primary.mean_nonrich, width=w, label='Cue absent')
    ax.bar(x+w/2, primary.mean_rich, width=w, label='Cue present')
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha='right')
    ax.set_ylabel('Specialization margin'); ax.axhline(0, lw=.8); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out/'attribute_specialization_group_means.pdf', bbox_inches='tight'); plt.close(fig)

    # Plot 2: appearance dose response
    fig, ax = plt.subplots(figsize=(5.5,4.2))
    ax.bar(np.arange(3), dose.mean_delta_raw)
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(dose.appearance_keyword_count)
    ax.set_xlabel('Appearance-keyword count in reference caption')
    ax.set_ylabel('Raw-branch specialization margin'); ax.axhline(0, lw=.8)
    fig.tight_layout(); fig.savefig(out/'appearance_keyword_dose_response.pdf', bbox_inches='tight'); plt.close(fig)

    print('\n=== SUMMARY ===')
    print(summary.to_string(index=False))
    print('\n=== DOSE RESPONSE ===')
    print(dose.to_string(index=False))
    print('\n[OUTPUT DIR]', out)


if __name__ == '__main__':
    main()
