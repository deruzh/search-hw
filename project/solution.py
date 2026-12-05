#!/usr/bin/env python3
# VK MARCO. Переранжирование кандидатов.
#
# Обучение:  ./solution.py data --train --submission_file=submission.csv
# Сабмишн:   ./solution.py data --submission_file=submission.csv

import argparse
import csv
import os
import re
from collections import Counter, defaultdict
from itertools import pairwise
from math import sqrt
from multiprocessing import get_context
from pathlib import Path
from timeit import default_timer as timer
from urllib.parse import unquote
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRanker, Pool
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from scipy.sparse import csr_matrix
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from Stemmer import Stemmer
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, BertTokenizerFast


SEED = 2026
THREADS = min(8, os.cpu_count() or 1)
WORDS = re.compile(r'[^\W_]+')
STEMMER = Stemmer('russian')
INPUTS = ('vkmarco-doctrain-queries.tsv', 'vkmarco-doceval-queries.tsv',
          'vkmarco-doctrain-qrels.tsv', 'objects.csv', 'vkmarco-docs.tsv')
BASELINES = ('bm25f', 'bm25f_title4', 'bm25f_title16', 'bm25f_body55', 'bm25f_body85')
TEXT = ('bm25f', 'bm25_title', 'bm25_body', 'coverage', 'title_coverage', 'body_coverage',
        'lead_coverage', 'url_coverage', 'title_phrase', 'lead_phrase', 'title_exact',
        'passage_coverage', 'title_length', 'body_length', 'query_length')
LOCAL = ('pool_bm25f', 'pool_coverage', 'passage_gap')


# Данные

def document_rows(path, start, end, lookup):
    with path.open('rb') as source:
        # выровнять границу блока по началу строки
        if start:
            source.seek(start - 1)
            if source.read(1) != b'\n':
                source.readline()
        while source.tell() < end and (line := source.readline()):
            doc, _, fields = line.partition(b'\t')
            matched = lookup.get(doc)
            if matched:
                yield matched, fields.decode('utf-8').split('\t', 2)


def document_candidates(rows):
    documents = defaultdict(list)
    for index, (query, doc) in enumerate(zip(rows['query'], rows['doc'])):
        documents[doc.encode('utf-8')].append((index, query))
    return documents


def corpus_blocks(path, min_bytes=None):
    size = path.stat().st_size
    blocks = 64 if min_bytes is None else min(64, max(1, (size + min_bytes - 1) // min_bytes))
    cuts = np.linspace(0, size, blocks + 1, dtype=np.int64)
    return [(path, int(start), int(end)) for start, end in pairwise(cuts)]


def words(text):
    return WORDS.findall(text.lower().replace('ё', 'е'))


def read_input(root):
    queries, ids, rows = [], [], []
    for name in INPUTS[:2]:
        mapping = {}
        with (root / name).open(encoding='utf-8') as source:
            for line in source:
                qid, text = line.rstrip('\n').split('\t', 1)
                original = words(text)
                terms = STEMMER.stemWords(original)
                mapping[qid] = len(queries)
                queries.append((text, tuple(dict.fromkeys(terms)), set(original), set(pairwise(terms))))
        ids.append(mapping)
    with (root / INPUTS[2]).open(encoding='utf-8') as source:
        for line in source:
            qid, _, doc, label = line.split()
            rows.append((ids[0][qid], doc, int(label), None))
    with (root / INPUTS[3]).open(encoding='utf-8', newline='') as source:
        for row in csv.DictReader(source):
            rows.append((ids[1][row['QueryId']], row['DocumentId'], -1, row['ObjectId']))
    return queries, pd.DataFrame(rows, columns=['query', 'doc', 'label', 'object'])


def split(data):
    queries = np.random.default_rng(SEED).permutation(np.sort(data['query'].unique()))
    n = len(queries) * 15 // 100
    return tuple(data[data['query'].isin(group)].sort_values('query', kind='stable')
                 for group in (queries[2 * n:], queries[n:2 * n], queries[:n]))


# BM25F и локальный контраст

def init_scan(doc_rows, queries, vocabulary):
    global SCAN_ROWS, SCAN_QUERIES, SCAN_WORDS
    SCAN_ROWS, SCAN_QUERIES, SCAN_WORDS = doc_rows, queries, vocabulary


def scan(task):
    path, start, end = task
    rows, frequencies, features = [], [], []
    df = Counter()
    count = title_total = body_total = 0
    for candidates, (url, title, body) in document_rows(path, start, end, SCAN_ROWS):
        title_raw = words(title)
        title = STEMMER.stemWords(title_raw)
        body = STEMMER.stemWords(words(body))
        lead = body[:230]
        counts = tuple(map(Counter, (title, body, lead, STEMMER.stemWords(words(unquote(url))))))
        count += 1
        title_total += len(title)
        body_total += len(body)
        df.update(SCAN_WORDS.intersection(counts[0].keys() | counts[1].keys()))
        title_pairs, lead_pairs = set(pairwise(title)), set(pairwise(lead))
        exact_title = set(title_raw)
        passages = [set(body[i:i + 96]) for i in range(0, min(len(body), 1024), 64)]
        for i, qid in candidates:
            _, terms, exact, bigrams = SCAN_QUERIES[qid]
            rows.append(i)
            frequencies.extend(tuple(table[t] for table in counts) for t in terms)
            features.append((len(title), len(body), len(terms),
                             len(exact & exact_title) / max(1, len(exact)),
                             len(bigrams & title_pairs) / max(1, len(bigrams)),
                             len(bigrams & lead_pairs) / max(1, len(bigrams)),
                             max((len(p.intersection(terms)) for p in passages), default=0)
                             / max(1, len(terms))))
    return (np.asarray(rows, dtype=int), np.asarray(frequencies, dtype=np.int32).reshape(-1, 4),
            np.asarray(features, dtype=np.float32).reshape(-1, 7), df, (count, title_total, body_total))


def collect(root, queries, rows, offsets, threads):
    docs = document_candidates(rows)
    vocabulary = {term for _, terms, _, _ in queries for term in terms}
    tasks = corpus_blocks(root / INPUTS[4], min_bytes=32_000_000)
    present = np.zeros(len(rows), dtype=bool)
    tf = np.zeros((offsets[-1], 4), dtype=np.float32)
    features = np.zeros((len(rows), 7), dtype=np.float32)
    df, totals = Counter(), np.zeros(3, dtype=np.int64)
    with get_context('fork').Pool(min(threads, len(tasks)), init_scan, (docs, queries, vocabulary)) as pool:
        for step, (indices, counts, stats, batch_df, sums) in enumerate(pool.imap_unordered(scan, tasks), 1):
            present[indices] = True
            features[indices] = stats
            blocks = [np.arange(offsets[i], offsets[i + 1]) for i in indices]
            if blocks:
                tf[np.concatenate(blocks)] = counts
            totals += sums
            df.update(batch_df)
            if step == len(tasks) or step % 8 == 0:
                print(f'corpus blocks {step}/{len(tasks)}', flush=True)
    if not present.all():
        raise ValueError(f'В корпусе не найден документ {rows.loc[~present, "doc"].iloc[0]}')
    return tf, features, df, totals


def build_features(root, threads=THREADS):
    queries, rows = read_input(root)
    qs = rows['query'].to_numpy()
    qlength = np.array([len(q[1]) for q in queries])
    offsets = np.r_[0, np.cumsum(qlength[qs])]
    row_ids = np.repeat(np.arange(len(rows)), np.diff(offsets))
    term_ids = np.concatenate([np.arange(len(queries[q][1])) for q in qs])
    tf, stats, df, totals = collect(root, queries, rows, offsets, threads)
    title, body, qlen, exact, title_phrase, lead_phrase, passage = stats.T
    count, title_total, body_total = totals
    sizes = np.maximum(1, title_total / count), np.maximum(1, body_total / count)

    # посчитать IDF по корпусу кандидатов и отдельно по списку текущего запроса
    words_flat = [term for _, terms, _, _ in queries for term in terms]
    qoffsets = np.r_[0, np.cumsum(qlength)]
    slots = qoffsets[qs[row_ids]] + term_ids
    qcounts = np.bincount(qs, minlength=len(queries))
    doc_match = (tf[:, 0] + tf[:, 1]) > 0
    global_idf = np.array([np.log1p((count - df[t] + 0.5) / (df[t] + 0.5)) for t in words_flat])[slots]
    pool_df = np.bincount(slots, weights=doc_match, minlength=len(words_flat))[slots]
    pool_idf = np.log1p((qcounts[qs[row_ids]] - pool_df + 0.5) / (pool_df + 0.5))

    def aggregate(values):
        return np.bincount(row_ids, weights=values, minlength=len(rows))

    def bm25(values, idf):
        return aggregate(idf * 3 * values / (2 + values))

    # нормировать частоты по длине поля, затем взвесить Title и Body
    norm_title = tf[:, 0] / (0.6 + 0.4 * (title / sizes[0])[row_ids])
    norm_body = tf[:, 1] / (0.3 + 0.7 * (body / sizes[1])[row_ids])
    features = {}
    features['bm25f'] = bm25(8 * norm_title + norm_body, global_idf)
    for weight in (4, 16):
        features[f'bm25f_title{weight}'] = bm25(weight * norm_title + norm_body, global_idf)
    for b in (0.55, 0.85):
        normal = tf[:, 1] / (1 - b + b * (body / sizes[1])[row_ids])
        features[f'bm25f_body{int(100 * b)}'] = bm25(8 * norm_title + normal, global_idf)
    features['bm25_title'] = bm25(norm_title, global_idf)
    features['bm25_body'] = bm25(norm_body, global_idf)
    denom = np.maximum(1, qlen)
    coverage = aggregate(doc_match) / denom
    features['coverage'] = coverage
    for col, zone in enumerate(('title', 'body', 'lead', 'url')):
        features[f'{zone}_coverage'] = aggregate(tf[:, col] > 0) / denom
    features.update(title_exact=exact, title_phrase=title_phrase, lead_phrase=lead_phrase,
                    passage_coverage=passage, title_length=title, body_length=body, query_length=qlen)
    # в первой пробе контраст снизил dev. Позже эти признаки вошли в расширенный набор
    features.update(pool_bm25f=bm25(8 * norm_title + norm_body, pool_idf),
                    pool_coverage=aggregate(pool_idf * doc_match) / np.maximum(1e-12, aggregate(pool_idf)),
                    passage_gap=coverage - passage)
    rows = pd.concat([rows, pd.DataFrame(features, dtype=np.float32)], axis=1)
    rows['text'] = [queries[q][0] for q in qs]
    return rows


def load_features(root, threads=THREADS, cache=None):
    root = Path(root).resolve()
    stamp = (1, str(root), [(name, (root / name).stat().st_size, (root / name).stat().st_mtime_ns)
                            for name in INPUTS])
    if cache and cache.is_file():
        previous, data = pd.read_pickle(cache)
        if previous == stamp:
            print('feature cache ready', flush=True)
            return data
    data = build_features(root, threads)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix('.tmp')
        pd.to_pickle((stamp, data), temporary)
        temporary.replace(cache)
    return data


# Ранги признаков и CatBoost

def numeric(rows, rich, feedback, lsa):
    out = rows[list(dict.fromkeys(TEXT + LOCAL + BASELINES))].copy()
    out['has_digit'] = rows.text.str.contains(r'\d', regex=True).astype('int8')
    out['has_latin'] = rows.text.str.contains('[A-Za-z]', regex=True).astype('int8')
    out['pool_size'] = rows['query'].map(rows['query'].value_counts())
    out = pd.concat([out, rich.select_dtypes(include='number'), feedback, lsa], axis=1)
    q = rows['query']
    skip = {'query_length', 'has_digit', 'has_latin', 'pool_size'}
    rank_columns = [column for column in out if column not in skip]
    prefixes = ('bm25', 'prf', 'lsa', 'dense', 'raw_title', 'idf_', 'win')
    scale_columns = [column for column in rank_columns if column.startswith(prefixes)]
    # добавить относительные ранги внутри запроса, равные значения усреднить
    ranked = out[rank_columns].groupby(q, sort=False).rank(method='average', pct=True).add_suffix('__r')
    scores = out[scale_columns]
    group = scores.groupby(q, sort=False)
    ratio = (scores / group.transform('max').where(lambda v: v.abs() > 1e-7, 1)).add_suffix('__max')
    centered = (scores - group.transform('mean')).add_suffix('__mean')
    return pd.concat([out, ranked.astype(np.float32), ratio.astype(np.float32), centered.astype(np.float32)], axis=1)


def fit_ranker(rows, values, iterations, threads):
    # обучить финальный CatBoost на всех размеченных запросах
    train = rows[rows.label >= 0].sort_values('query', kind='stable')
    pool = Pool(values.loc[train.index], train.label, group_id=train['query'])
    return CatBoostRanker(
        loss_function='YetiRank:mode=NDCG;top=10;dcg_type=Exp',
        eval_metric='NDCG:top=10;type=Exp', depth=6, iterations=iterations,
        learning_rate=.07, l2_leaf_reg=6, random_strength=.5, random_seed=SEED,
        thread_count=threads, allow_writing_files=False, verbose=100,
    ).fit(pool)


# Совпадения в заголовке, тексте и URL

DIGIT = re.compile(r'\d')
CYR = re.compile('[а-яё]')
TRANSLIT = dict(zip('абвгдежзийклмнопрстуфхцчшщъыьэюя',
                    'a b v g d e zh z i y k l m n o p r s t u f kh ts ch sh shch - y - e yu ya'.split(), strict=True))
DOC = ('url_size', 'url_depth', 'url_root', 'url_ru', 'url_com', 'url_rf', 'url_params',
       'body_unique', 'title_in_body', 'body_cyr', 'body_digits', 'title_unique', 'body_lines',
       'host_tokens', 'url_tokens', 'title_punct', 'body_punct')
PAIR = ('raw_title_cov', 'raw_body_cov', 'raw_url_cov', 'host_cov', 'translit_host_cov', 'translit_url_cov',
        'first30_cov', 'first100_cov', 'raw_lead_cov', 'raw_title_density', 'raw_body_density',
        'stem_title_density', 'stem_body_density', 'raw_title_tf', 'raw_body_tf', 'url_tf',
        'raw_title_phrase', 'raw_body_phrase', 'stem_title_phrase', 'stem_body_phrase', 'title_start',
        'title_trigram', 'url_trigram', 'trigram_contain', 'title_first_pos', 'body_first_pos',
        'title_min_span', 'body_min_span', 'win30', 'win128', 'win512', 'idf_raw_title',
        'idf_raw_body', 'idf_title', 'idf_body', 'meanpos', 'body_saturation', 'title_saturation',
        'host_title', 'raw_title_bigrams', 'lead_stem_bigrams', 'tail_body_cov')


def grams(s):
    return {s[i:i + 3] for i in range(len(s) - 2)}


def clean_host(host):
    host = host.removeprefix('www.').split(':', 1)[0].strip('.')
    labels = host.split('.')
    n = 3 if len(labels) > 2 and len(labels[-1]) == 2 and labels[-2] in ('co', 'com', 'net', 'org', 'ac', 'gov') else 2
    return host, '.'.join(labels[-n:])


def prepare(query):
    raw = words(query)
    stem = STEMMER.stemWords(raw)
    uniq = set(stem)
    runiq = set(raw)
    joined = ' '.join(raw)
    return (raw, stem, runiq, uniq, joined, ' '.join(stem), grams(' ' + joined + ' '),
            set(pairwise(raw)), set(pairwise(stem)),
            {word:''.join(TRANSLIT.get(c, c).replace('-', '') for c in word) for word in runiq if CYR.search(word)})


def min_span(points, n):
    if n < 2 or not points:
        return -1
    count = defaultdict(int)
    left = 0
    best=float('inf')
    for pos, term in points:
        count[term] += 1
        while len(count) == n:
            lo, t = points[left]
            best = min(best, pos - lo + 1)
            count[t] -= 1
            if not count[t]:
                del count[t]
            left += 1
    return best / n


def window(points, width):
    left = best = 0
    count = defaultdict(int)
    for p, t in points:
        count[t] += 1
        while p - points[left][0] >= width:
            old = points[left][1]
            count[old] -= 1
            if not count[old]:
                del count[old]
            left += 1
        best = max(best, len(count))
    return best


def init_rich(row_map, q, idf):
    global MAP, QUERY, IDF
    MAP, QUERY, IDF = row_map, q, idf


def scan_rich(task):
    path, start, end = task
    indices = []
    numeric = []
    pages = []
    for matched, (url, title, body) in document_rows(path, start, end, MAP):
        url = unquote(url.lower().replace('ё', 'е')).strip()
        cleaned = url.split('://', 1)[-1].lstrip('/')
        host, _, pathpart = cleaned.partition('/')
        host, domain = clean_host(host.partition('?')[0])
        title0, body0, url0, host0 = words(title), words(body), words(cleaned), words(host)
        titleS, bodyS = map(STEMMER.stemWords, (title0, body0))
        ct, cb, cs, cd, cu = map(Counter, (title0, body0, titleS, bodyS, url0))
        Lt, Lb = max(1, len(title0)), max(1, len(body0))
        gt = grams(' ' + ' '.join(title0) + ' ')
        gu = grams(' ' + ' '.join(url0) + ' ')
        titletext = ' ' + ' '.join(title0) + ' '
        bodytext = ' ' + ' '.join(body0) + ' '
        titlestem = ' ' + ' '.join(titleS) + ' '
        bodystem = ' ' + ' '.join(bodyS) + ' '
        lead = bodyS[:230]
        lead0 = set(body0[:230])
        prefixes = (set(bodyS[:30]), set(bodyS[:100]), set(bodyS[230:]))
        title_bigrams = set(pairwise(title0))
        lead_bigrams = set(pairwise(lead))
        nchar = max(1, len(body))
        doc_features = (len(url), pathpart.partition('?')[0].strip('/').count('/') + bool(pathpart.strip('/')),
                      not pathpart.partition('?')[0].strip('/'), domain.endswith('.ru'), domain.endswith('.com'),
                      domain.endswith(('.рф', '.xn--p1ai')), url.count('&') + ('?' in url), len(cb) / Lb,
                      len(ct.keys() & cb.keys()) / max(1, len(ct)), len(CYR.findall(body.lower())) / nchar,
                      len(DIGIT.findall(body)) / nchar, len(ct) / Lt, body.count('\n'), len(host0), len(url0),
                      1 - sum(map(len, title0)) / max(1, len(title)), 1 - sum(map(len, body0)) / nchar)
        # собрать позиции термов для фраз, ближайших совпадений и окон
        positions_t = defaultdict(list)
        positions_b = defaultdict(list)
        relevant = set().union(*(QUERY[q][3] for _, q in matched))
        for i, t in enumerate(titleS):
            if t in relevant:
                positions_t[t].append(i)
        for i, t in enumerate(bodyS):
            if t in relevant:
                positions_b[t].append(i)
        for index, qid in matched:
            _, _, runiq, uniq, joined, stemjoin, qg, qrb, qsb, tr = QUERY[qid]
            n0, n = max(1, len(runiq)), max(1, len(uniq))
            rth, rbo = len(runiq & ct.keys()), len(runiq & cb.keys())
            sth, sbo = len(uniq & cs.keys()), len(uniq & cd.keys())
            raw_tf, raw_bf, url_tf = (sum(a[t] for t in runiq) for a in (ct, cb, cu))
            match_t = sorted((p, t) for t in uniq for p in positions_t.get(t, ()))
            match_b = sorted((p, t) for t in uniq for p in positions_b.get(t, ()))
            payload_bigrams = (len(qrb & title_bigrams) / max(1, len(qrb)), len(qsb & lead_bigrams) / max(1, len(qsb)))
            getw = IDF[qid].get
            total = sum(map(getw, uniq)) or 1
            norm = {t:getw(t) / total for t in uniq}
            raw_idf = {t:norm.get(STEMMER.stemWord(t), 0) for t in runiq}
            values = (rth / n0, rbo / n0, len(runiq & cu.keys()) / n0, len(runiq & set(host0)) / n0,
                    sum(bool(s) and s in host for s in tr.values()) / n0,
                    sum(bool(s) and s in cleaned for s in tr.values()) / n0,
                    len(uniq & prefixes[0]) / n, len(uniq & prefixes[1]) / n, len(runiq & lead0) / n0,
                    raw_tf / Lt, raw_bf / Lb, sum(cs[t] for t in uniq) / Lt, sum(cd[t] for t in uniq) / Lb,
                    raw_tf, raw_bf, url_tf, bool(joined and ' ' + joined + ' ' in titletext),
                    bool(joined and ' ' + joined + ' ' in bodytext), bool(stemjoin and ' ' + stemjoin + ' ' in titlestem),
                    bool(stemjoin and ' ' + stemjoin + ' ' in bodystem), bool(joined and titletext.startswith(' ' + joined + ' ')),
                    len(qg & gt) / max(1, len(qg | gt)), len(qg & gu) / max(1, len(qg | gu)), len(qg & gt) / max(1, len(qg)),
                    match_t[0][0] if match_t else -1, match_b[0][0] if match_b else -1,
                    min_span(match_t, sth), min_span(match_b, sbo), window(match_b, 30) / n, window(match_b, 128) / n,
                    window(match_b, 512) / n, sum(raw_idf[t] for t in runiq & ct.keys()),
                    sum(raw_idf[t] for t in runiq & cb.keys()), sum(norm[t] for t in uniq & cs.keys()),
                    sum(norm[t] for t in uniq & cd.keys()),
                    sum(positions_b[t][0] for t in uniq & positions_b.keys()) / max(1, sbo),
                    sum(norm[t] * min(5, cd[t]) for t in uniq), sum(norm[t] * min(5, cs[t]) for t in uniq),
                    len(set(host0) & ct.keys()) / max(1, len(set(host0))), *payload_bigrams, len(uniq & prefixes[2]) / n)
            indices.append(index)
            numeric.append(doc_features + values)
            pages.append((domain, host, ' '.join(titleS[:70]), ' '.join(bodyS[:105])))
    return np.asarray(indices, dtype=int), np.asarray(numeric, dtype=np.float32).reshape(-1, len(DOC + PAIR)), pages


def build_rich(root, data, threads):
    query = {q:prepare(text) for q, text in data.groupby('query').text.first().items()}
    qdocs = document_candidates(data)
    df = Counter(t for q in query.values() for t in q[3])
    weights = {q:{t:float(np.log1p((len(query) + .5) / (df[t] + .5))) for t in item[3]} for q, item in query.items()}
    tasks = corpus_blocks(root / INPUTS[4])
    result = np.zeros((len(data), len(DOC + PAIR)), dtype=np.float32)
    profiles = np.empty((len(data), 4), dtype=object)
    seen = np.zeros(len(data), dtype=bool)
    with get_context('fork').Pool(threads, init_rich, (qdocs, query, weights)) as pool:
        for i, (idx, features, docs) in enumerate(pool.imap_unordered(scan_rich, tasks), 1):
            result[idx] = features
            seen[idx] = True
            if len(idx):
                profiles[idx] = docs
            if i % 8 == 0:
                print('rich blocks', i, '/', len(tasks), flush=True)
    assert seen.all()
    values = pd.DataFrame(result, columns=DOC + PAIR)
    keys = pd.DataFrame(profiles, columns=('domain', 'host', 'title_words', 'lead_words'))
    return pd.concat([values, keys], axis=1)


# Оценки доменов

def shrink(keys, queries, targets, train, n_queries):
    key_ids = np.unique(keys, return_inverse=True)[1]
    pair_ids = np.unique(key_ids * n_queries + queries, return_inverse=True)[1]
    key_count = np.bincount(key_ids[train], minlength=int(key_ids.max()) + 1)
    pair_count = np.bincount(pair_ids[train], minlength=int(pair_ids.max()) + 1)
    # вычесть вклад текущего запроса из числа оценок и их суммы
    count = key_count[key_ids] - pair_count[pair_ids]
    sums = []
    for target in targets.T:
        key_sum = np.bincount(key_ids[train], target[train], minlength=len(key_count))
        pair_sum = np.bincount(pair_ids[train], target[train], minlength=len(pair_count))
        sums.append(key_sum[key_ids] - pair_sum[pair_ids])
    return count, np.column_stack(sums)


def domain_priors(rows, profiles, fit_ids):
    fit = np.zeros(len(rows), dtype=bool)
    fit[fit_ids] = True
    q = rows['query'].to_numpy(dtype=np.int64)
    labels = rows['label'].to_numpy(dtype=float)
    good = (labels == 3).astype(float)
    means = rows['label'].groupby(rows['query']).transform('mean').to_numpy()
    targets = np.column_stack([labels - means, good - good[fit].mean(), labels - labels[fit].mean()])
    n_queries = int(q.max()) + 1
    outputs = {}
    domains = None
    for zone in ('domain', 'host'):
        keys = pd.factorize(profiles[zone], sort=False)[0].astype(np.int64)
        if zone == 'domain':
            domains = keys
        counts, sums = shrink(keys, q, targets, fit, n_queries)
        outputs[f'{zone}_label_count']=np.log1p(counts)
        for col, method in enumerate(('residual', 'high', 'mean')):
            outputs[f'{zone}_{method}']=sums[:,col]/(counts+12)
    # сгладить статистику домена для каждого терма запроса
    q_terms = {k:tuple(dict.fromkeys(STEMMER.stemWords(words(v)))) for k, v in rows.groupby('query').text.first().items()}
    lex = {term:i for i, term in enumerate(sorted(set().union(*q_terms.values())))}
    pair_rows = np.repeat(np.arange(len(rows)), [len(q_terms[k]) for k in q])
    term_ids = np.fromiter((lex[t] for k in q for t in q_terms[k]), dtype=np.int64, count=len(pair_rows))
    keys = domains[pair_rows] * len(lex) + term_ids
    counts, sums = shrink(keys, q[pair_rows], targets[pair_rows], fit[pair_rows], n_queries)
    for col, name in enumerate(('topic_residual', 'topic_high', 'topic_mean')):
        weighted = np.bincount(pair_rows, sums[:, col] / (counts + 8), minlength=len(rows))
        outputs[name] = weighted / np.maximum(1, np.bincount(pair_rows, minlength=len(rows)))
    outputs['topic_count'] = np.bincount(pair_rows, np.log1p(counts), minlength=len(rows))
    return pd.DataFrame(outputs, dtype=np.float32)


# Rocchio и LSA

def similarity(titles, leads, query, separate=False):
    n = len(titles)
    terms = [Counter(title.split()) for title in titles]
    if not separate:
        for profile, lead in zip(terms, leads):
            profile.update(lead.split())
    df = Counter(term for profile in terms for term in profile if term not in query)
    vocab = {term: (i, np.log1p((n - f + 0.5) / (f + 0.5))) for i, (term, f) in enumerate(df.items())}
    offsets = [0]
    indices, values = [], []
    for profile in terms:
        row = [(vocab[t][0], vocab[t][1] * np.log1p(tf)) for t, tf in profile.items() if t in vocab]
        denom = np.sqrt(sum(v * v for _, v in row)) or 1
        indices.extend(t for t, _ in row)
        values.extend(v / denom for _, v in row)
        offsets.append(len(indices))
    mat = csr_matrix((np.asarray(values, dtype=np.float32), indices, offsets), shape=(n, len(vocab)))
    products = (mat @ mat.T).toarray()
    np.fill_diagonal(products, 0)
    return products


def mean_top_similarity(similarity, selected, dtype):
    # сходство с собой обнулено, поэтому исключить кандидата и из числа соседей
    count = np.full(len(similarity), len(selected), dtype=dtype)
    count[selected] -= 1
    return similarity[:, selected].sum(axis=1) / np.maximum(1, count)


def feedback_features(rows, profiles):
    scores = rows['bm25f'].to_numpy()
    titles = profiles.title_words.to_numpy()
    leads = profiles.lead_words.to_numpy()
    hosts = profiles.host.to_numpy()
    domains = profiles.domain.to_numpy()
    names = ('prf3', 'prf8', 'prf16', 'prf_all', 'prf_title', 'prf_nohost', 'prf_near', 'prf_spread',
             'prf_neighbor_bm25', 'prf_neighbors', 'host_count', 'domain_count', 'samehost_best')
    features = np.zeros((len(rows), len(names)), dtype=np.float32)
    for i, inds in enumerate(rows.groupby('query', sort=False).indices.values(), 1):
        n = len(inds)
        bm25 = scores[inds]
        order = np.argsort(-bm25, kind='stable')
        sizes = (3, 8, 16, n)
        query = set(STEMMER.stemWords(words(rows.text.iat[inds[0]])))
        docs, content, h, d = titles[inds], leads[inds], hosts[inds], domains[inds]
        # сравнить документы по термам сверх слов запроса
        sim = similarity(docs, content, query)
        sim_t = similarity(docs, content, query, separate=True)
        mask = h[:, None] == h[None, :]
        domain_mask = d[:, None] == d[None, :]
        for col, k in enumerate(sizes):
            features[inds, col] = mean_top_similarity(sim, order[:k], float)
        features[inds, 4] = sim_t.sum(axis=1) / max(1, n - 1)
        features[inds, 5] = (sim * ~mask).sum(axis=1) / np.maximum(1, (~mask).sum(axis=1))
        features[inds, 6] = sim.max(axis=1)
        features[inds, 7] = sim.std(axis=1)
        features[inds, 8] = sim @ bm25 / np.maximum(1e-6, sim.sum(axis=1))
        features[inds, 9] = (sim > .35).sum(axis=1)
        features[inds, 10] = mask.sum(axis=1)
        features[inds, 11] = domain_mask.sum(axis=1)
        features[inds, 12] = np.where(mask, bm25[None, :], 0).max(axis=1)
        if i % 3000 == 0:
            print('feedback queries', i, flush=True)
    return pd.DataFrame(features, columns=names)


def lsa_features(rows, profiles, dims=96):
    # получить одно представление документа из TF-IDF заголовка и начала текста
    unique = ~rows.doc.duplicated()
    titles = profiles.loc[unique, 'title_words']
    corpus = titles + ' ' + titles + ' ' + profiles.loc[unique, 'lead_words']
    encoder = TfidfVectorizer(
        lowercase=False, tokenizer=str.split, token_pattern=None, min_df=4,
        max_df=.35, max_features=80_000, sublinear_tf=True, dtype=np.float32,
    )
    matrix = encoder.fit_transform(corpus)
    del corpus
    print('Sparse matrix', matrix.shape, matrix.nnz, flush=True)
    model = TruncatedSVD(n_components=dims, n_iter=4, random_state=SEED)
    whole = model.fit_transform(matrix)
    del matrix
    print('SVD variance', model.explained_variance_ratio_.sum(), flush=True)
    index = pd.Series(np.arange(len(whole)), index=rows.loc[unique, 'doc']).reindex(rows['doc']).to_numpy()
    queries = rows.groupby('query').text.first().reindex(np.arange(rows['query'].max() + 1)).fillna('')
    qvectors = model.transform(encoder.transform([' '.join(STEMMER.stemWords(words(q))) for q in queries]))
    qids = rows['query'].to_numpy()
    features = {}
    for size in (32, 64, dims):
        docs = normalize(whole[:, :size], copy=True)
        qv = normalize(qvectors[:, :size], copy=True)
        features[f'lsa{size}_query'] = np.einsum('ij,ij->i', docs[index], qv[qids])
    title = normalize(model.transform(encoder.transform(titles)))
    features['lsa_title_query'] = np.einsum('ij,ij->i', title[index], qv[qids])
    dense = docs
    top8 = np.zeros(len(rows), dtype=np.float32)
    top20 = top8.copy()
    all_ = top8.copy()
    weighted = top8.copy()
    scores = rows.bm25f.to_numpy()
    for inds in rows.groupby('query', sort=False).indices.values():
        group = dense[index[inds]]
        sim = group @ group.T
        np.fill_diagonal(sim, 0)
        order = np.argsort(-scores[inds], kind='stable')
        for k, result in [(8, top8), (20, top20)]:
            result[inds] = mean_top_similarity(sim, order[:k], np.float32)
        all_[inds] = sim.sum(axis=1) / max(1, len(inds) - 1)
        w = np.maximum(0, scores[inds]).astype(np.float32)
        weighted[inds] = (sim @ w) / np.maximum(1e-6, w.sum() - w)
    features.update(lsa_top8=top8, lsa_top20=top20, lsa_all=all_, lsa_weighted=weighted)
    return pd.DataFrame(features, dtype=np.float32)


# Перенос оценок между запросами

def query_neighbors(rows, k=81):
    queries = rows.groupby('query').text.first().reindex(np.arange(rows['query'].max() + 1)).fillna('')
    terms = [' '.join(words(q)) for q in queries]
    # найти похожие запросы по символьным триграммам и четырёхграммам
    vectorizer = TfidfVectorizer(
        analyzer='char_wb', ngram_range=(3, 4), min_df=2, max_df=.4, dtype=np.float32,
    )
    vectors = vectorizer.fit_transform(terms)
    indices = np.zeros((len(queries), k), dtype=np.int32)
    values = np.zeros((len(queries), k), dtype=np.float32)
    transposed = vectors.T.tocsr()
    for i in range(0, len(queries), 256):
        sim = (vectors[i:i + 256] @ transposed).toarray()
        sim[np.arange(len(sim)), np.arange(i, i + len(sim))] = 0
        top = np.argpartition(sim, -k, axis=1)[:, -k:]
        scores = np.take_along_axis(sim, top, axis=1)
        order = np.argsort(-scores, axis=1, kind='stable')
        indices[i:i + len(sim)] = np.take_along_axis(top, order, axis=1)
        values[i:i + len(sim)] = np.take_along_axis(scores, order, axis=1)
    dense = normalize(TruncatedSVD(n_components=64, n_iter=5, random_state=SEED).fit_transform(vectors))
    coarse = MiniBatchKMeans(n_clusters=64, n_init=3, random_state=SEED).fit_predict(dense)
    fine = MiniBatchKMeans(n_clusters=256, n_init=3, random_state=SEED).fit_predict(dense)
    return indices, values, coarse, fine


def neighbor_priors(rows, profiles, fit_ids, listed):
    q = rows['query'].to_numpy(dtype=np.int64)
    fit = np.zeros(len(rows), dtype=bool)
    fit[fit_ids] = True
    fit_queries = np.zeros(q.max() + 1, dtype=bool)
    fit_queries[q[fit]] = True
    neighbors, weights, coarse, fine = listed
    labels = rows['label'].to_numpy(dtype=float)
    residual = labels - rows.label.groupby(rows['query']).transform('mean').to_numpy()
    good = (labels == 3).astype(float)
    good -= good[fit].mean()
    target = np.column_stack([residual, good])
    domain = pd.factorize(profiles.domain)[0].astype(np.int64)
    host = pd.factorize(profiles.host)[0].astype(np.int64)
    outputs = {}
    # перенести оценки того же домена или хоста от соседних запросов
    for name, cid in [('domain', domain), ('host', host)]:
        size = cid.max() + 1
        keys, inverse, counts = np.unique(q[fit] * size + cid[fit], return_inverse=True, return_counts=True)
        residuals = np.bincount(inverse, residual[fit]) / counts
        best = np.bincount(inverse, good[fit]) / counts
        out = np.zeros((len(rows), 3), dtype=np.float32)
        for query, loc in rows.groupby('query', sort=False).indices.items():
            nbr = neighbors[query]
            ok = fit_queries[nbr] & (weights[query] > .07) & (nbr != query)
            if not ok.any():
                continue
            nbr = nbr[ok]
            w = weights[query][ok]**2
            lookup = nbr[None, :] * size + cid[loc, None]
            ix = np.searchsorted(keys, lookup).clip(max=len(keys) - 1)
            score = (keys[ix] == lookup) * w
            evidence = score.sum(axis=1)
            out[loc, 0] = (score * residuals[ix]).sum(axis=1) / (evidence + .25)
            out[loc, 1] = (score * best[ix]).sum(axis=1) / (evidence + .25)
            out[loc, 2] = evidence
        for i, k in enumerate(('residual', 'high', 'count')):
            outputs[f'transfer_{name}_{k}']=out[:,i]
    # добавить статистику домена по кластерам запросов
    for name, c in [('coarse', coarse), ('fine', fine)]:
        keys = domain * (c.max() + 1) + c[q]
        n, sums = shrink(keys, q, target, fit, int(q.max()) + 1)
        outputs[f'{name}_domain']=sums[:,0]/(n+8)
        outputs[f'{name}_domain_high']=sums[:,1]/(n+8)
        outputs[f'{name}_domain_n']=np.log1p(n)
    return pd.DataFrame(outputs, dtype=np.float32)


def cached(work, name, compute):
    path = work / f'{name}.pkl'
    if path.is_file():
        return pd.read_pickle(path)
    result = compute()
    temporary = path.with_suffix('.tmp')
    result.to_pickle(temporary)
    temporary.replace(path)
    return result


# Признаки финального CatBoost

def lexical_features(root, rows, work, threads):
    pages = cached(work, 'rich', lambda: build_rich(root, rows, threads))
    feedback = cached(work, 'feedback', lambda: feedback_features(rows, pages))
    latent = cached(work, 'lsa', lambda: lsa_features(rows, pages))
    lexical = numeric(rows, pages, feedback, latent)
    train = rows.index[rows.label >= 0]
    reputation = domain_priors(rows, pages, train)
    neighborhood = work / 'neighbors.npz'
    if neighborhood.is_file():
        with np.load(neighborhood) as archive:
            listed = tuple(archive[key] for key in archive.files)
    else:
        listed = query_neighbors(rows)
        np.savez(neighborhood, *listed)
    return pd.concat([lexical, reputation, neighbor_priors(rows, pages, train, listed)], axis=1)


# RuBERT-base
# RuBERT-tiny2 остался на уровне лексического максимума.
# В финале один RuBERT-base оценивает два фрагмента документа.

def init_contexts(docs, queries):
    global DOCS, QUERIES
    DOCS, QUERIES = docs, queries


def scan_contexts(task):
    path, start, end = task
    output = []
    for rows, (url, title, body) in document_rows(path, start, end, DOCS):
        title = ' '.join(title.replace('""', '"').strip('"').split())[:210]
        host = url.split('://', 1)[-1].lstrip('/').partition('/')[0][:60]
        body = body.replace('""', '"').strip('"')[:30_000]
        matches = list(WORDS.finditer(body))
        terms = STEMMER.stemWords([m.group().lower().replace('ё', 'е') for m in matches])
        lead = body[:matches[min(68, len(matches)) - 1].end()] if matches else ''
        # выбрать окно по суммарному весу совпавших термов
        slices = [frozenset(terms[i:i + 66]) for i in range(0, len(terms), 33)]
        for i, q in rows:
            weights = QUERIES[q]
            best = max(range(len(slices)), key=lambda k: sum(weights.get(t, 0) for t in slices[k]) / (1 + 0.035 * k), default=0)
            passage = body[matches[best * 33].start():matches[min(best * 33 + 66, len(matches)) - 1].end()] if matches else ''
            prefix = ' [SEP] '.join(filter(None, (title, host)))
            output.append((i, ' [SEP] '.join(filter(None, (prefix, ' '.join(passage.split())))),
                              ' [SEP] '.join(filter(None, (prefix, ' '.join(lead.split()))))))
    return output


def build_contexts(root, data, threads):
    query = {i:set(STEMMER.stemWords(words(t))) for i, t in data.groupby('query').text.first().items()}
    df = Counter(t for seq in query.values() for t in seq)
    q = {i:{t:float(np.log1p(len(query) / (df[t] + 1))) for t in seq} for i, seq in query.items()}
    docs = document_candidates(data)
    tasks = corpus_blocks(root / INPUTS[4])
    result = np.empty((len(data), 2), dtype=object)
    with get_context('fork').Pool(threads, init_contexts, (docs, q)) as pool:
        for i, chunk in enumerate(pool.imap_unordered(scan_contexts, tasks), 1):
            for index, best, lead in chunk:
                result[index] = (best, lead)
            if i % 8 == 0:
                print('passage blocks', i, '/64', flush=True)
    assert all(v is not None for v in result[:, 0])
    return pd.DataFrame(result, columns=['passage', 'lead'])


def encode_contexts(data, contexts, model, root, length=128):
    tokenizer = Tokenizer.from_file(str(model / 'tokenizer.json'))
    tokenizer.enable_truncation(max_length=length)
    tokenizer.enable_padding(length=length, pad_id=0, pad_token='[PAD]')
    queries = data.text.to_numpy()
    root.mkdir(exist_ok=True, parents=True)
    for name in ('passage', 'lead'):
        sentences = contexts[name].to_numpy()
        dest=root/f'{name}-ids.npy'
        ids = np.lib.format.open_memmap(dest.with_suffix('.partial'), mode='w+', dtype=np.int32, shape=(len(data), length))
        cut = np.zeros(len(data), dtype=np.int16)
        for start in range(0, len(data), 4096):
            end = min(start + 4096, len(data))
            pairs = tokenizer.encode_batch(list(zip(queries[start:end], sentences[start:end])))
            ids[start:end] = [pair.ids for pair in pairs]
            cut[start:end] = np.argmax([pair.type_ids for pair in pairs], axis=1)
            if end % 65536 == 0:
                print(name, end, flush=True)
        ids.flush()
        del ids
        dest.with_suffix('.partial').replace(dest)
        np.save(root/f'{name}-cut.npy',cut)
        print(name, len(cut), flush=True)


def input_tokens(root, work, rows, model, threads):
    directory = work / 'base-tokens'
    if not (directory / 'lead-cut.npy').is_file():
        contexts = cached(work, 'contexts', lambda: build_contexts(root, rows, threads))
        encode_contexts(rows, contexts, model, directory, 96)
    return directory


SDPA = F.scaled_dot_product_attention


def padded_attention(q, k, v, attn_mask=None, dropout_p=0., is_causal=False, *, scale=None, enable_gqa=False):
    # дополнить размерность головы для CUDA attention и перенести маску в QK
    width = q.shape[-1]
    if is_causal or (width % 8 == 0 and attn_mask is None):
        return SDPA(q, k, v, attn_mask, dropout_p, is_causal, scale=scale, enable_gqa=enable_gqa)
    total = (-width) % 8 if attn_mask is None else 1 + (-(width + 1)) % 8
    pad = total
    if attn_mask is not None:
        bias = attn_mask[..., :1, :].transpose(-1, -2).ne(0).to(k.dtype).expand_as(k[..., :1])
        q = torch.cat((q, torch.ones_like(q[..., :1])), dim=-1)
        k = torch.cat((k, -10000 * bias), dim=-1)
        pad -= 1
    q, k, v = F.pad(q, (0, pad)).contiguous(), F.pad(k, (0, pad)).contiguous(), F.pad(v, (0, total)).contiguous()
    return SDPA(q, k, v, None, dropout_p, False, scale=scale or 1 / sqrt(width), enable_gqa=enable_gqa)[..., :width]


class CrossEncoder(nn.Module):
    def __init__(self, path, pretrained=False):
        super().__init__()
        if pretrained:
            self.bert = AutoModel.from_pretrained(path, add_pooling_layer=False, attn_implementation='sdpa',
                                                use_safetensors=False, local_files_only=True)
        else:
            config = AutoConfig.from_pretrained(path, local_files_only=True)
            self.bert = AutoModel.from_config(config, add_pooling_layer=False, attn_implementation='sdpa')
        self.classifier = nn.Sequential(nn.Dropout(.10), nn.Linear(self.bert.config.hidden_size, 4))

    def forward(self, ids, mask, segments):
        with patch.object(F, "scaled_dot_product_attention", padded_attention):
            reps = self.bert(input_ids=ids, attention_mask=mask, token_type_ids=segments).last_hidden_state[:, 0]
        return self.classifier(reps).float()


class TokenPairs:
    def __init__(self, path):
        self.views = {}
        for name in ('lead', 'passage'):
            ids=np.load(path/f'{name}-ids.npy')
            cuts=np.load(path/f'{name}-cut.npy')
            self.views[name] = (torch.from_numpy(ids).cuda(), torch.from_numpy(cuts).cuda())
        self.positions = torch.arange(ids.shape[1], device='cuda')

    def batch(self, indices, name):
        ids, cuts = self.views[name]
        ids = ids[indices]
        mask = ids.ne(0)
        segments = ((self.positions[None, :] >= cuts[indices, None]) & mask).long()
        return ids, mask, segments


def order_scores(logits):
    probs = logits.softmax(dim=1)
    return probs @ logits.new_tensor((0., 1., 3., 7.))


@torch.inference_mode()
def predict_encoder(model, pairs, indices, batch=288):
    model.eval()
    out = {}
    for view in ('passage', 'lead'):
        prediction = []
        for start in range(0, len(indices), batch):
            index = torch.as_tensor(indices[start:start + batch], device='cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                values = model(*pairs.batch(index, view))
            prediction.append(order_scores(values).cpu().numpy())
        out[view] = np.concatenate(prediction)
    return out


def prepare_encoder(model_dir):
    if not (model_dir / 'pytorch_model.bin').is_file():
        snapshot_download(
            'ai-forever/ruBert-base', revision='05f37a2ca9e333fd18f30cd0c96c68d274793c69',
            allow_patterns=['config.json', 'vocab.txt', 'pytorch_model.bin'],
            local_dir=model_dir,
        )
    if not (model_dir / 'tokenizer.json').is_file():
        tokenizer = BertTokenizerFast(vocab_file=str(model_dir / 'vocab.txt'),
                                      do_lower_case=False, tokenize_chinese_chars=True)
        tokenizer.backend_tokenizer.save(str(model_dir / 'tokenizer.json'))


def batches(frame, rng, batch_size, limit):
    groups = list(frame.groupby('query', sort=False).indices.values())
    index = frame.index.to_numpy()
    labels, bm25 = frame.label.to_numpy(), frame.bm25f.to_numpy()

    def sample(group):
        if len(group) <= limit:
            return group
        chosen = []
        for grade, count in ((3, 5), (2, 5), (1, 3), (0, 1)):
            same = group[labels[group] == grade]
            chosen.extend(rng.choice(same, count, replace=False) if len(same) > count else same)
        remaining = np.setdiff1d(group, chosen)
        if len(chosen) < limit and len(remaining):
            ordered = remaining[np.argsort(-bm25[remaining], kind='stable')]
            chosen.extend(ordered[:limit - len(chosen)])
        return np.asarray(chosen, dtype=int)

    order = rng.permutation(len(groups))
    for i in range(0, len(groups), batch_size):
        queries = [sample(groups[j]) for j in order[i:i + batch_size]]
        sizes = list(map(len, queries))
        yield (index[np.concatenate(queries)], np.repeat(np.arange(len(sizes)), sizes),
               np.concatenate([np.arange(size) for size in sizes]), (len(sizes), max(sizes)))


def objective(logits, labels, groups, slots, shape):
    # совместить предсказание оценок и попарный порядок с весом для топ-10
    pointwise = F.cross_entropy(logits, labels, label_smoothing=.02)
    scores = torch.full(shape, -20., device=logits.device)
    scores[groups, slots] = order_scores(logits)
    gains = torch.full(shape, -1., device=logits.device)
    gains[groups, slots] = 2. ** labels - 1
    delta = gains[:, :, None] - gains[:, None, :]
    valid = (gains[:, None, :] >= 0) & (delta > 0)
    positions = scores.detach().argsort(dim=1, descending=True).argsort(dim=1)
    discount = torch.where(positions < 10, 1 / torch.log2(positions + 2.), 0.)
    weight = (discount[:, :, None] - discount[:, None, :]).abs().add(.13) * delta.clamp(min=0) * valid
    pairwise = F.softplus(scores[:, None, :] - scores[:, :, None]) * weight
    rank = pairwise.sum((1, 2)) / weight.sum((1, 2)).clamp_min(1e-8)
    return .60 * pointwise + .40 * rank.mean()


def fit_encoder(rows, tokens, model_dir, checkpoint):
    epochs, batch_size, limit = 2, 12, 14
    rate = 2.5e-5
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    # использовать только train для дообучения RuBERT
    fit, _, _ = split(rows[rows.label >= 0])
    pairs = TokenPairs(tokens)
    model = CrossEncoder(model_dir, pretrained=True).cuda()
    model.bert.embeddings.requires_grad_(False)
    for layer in model.bert.encoder.layer[:5]:
        layer.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=rate, weight_decay=.01, fused=True)
    steps = epochs * ((fit['query'].nunique() + batch_size - 1) // batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=rate, total_steps=steps,
                                                     pct_start=.1, anneal_strategy='cos',
                                                     div_factor=8, final_div_factor=10)
    labels = torch.tensor(rows.label.to_numpy(), device='cuda', dtype=torch.long)
    for epoch in range(epochs):
        model.train()
        for index, group, slot, shape in batches(fit, rng, batch_size, limit):
            ids, groups, slots = (torch.as_tensor(v, device='cuda') for v in (index, group, slot))
            view = 'lead' if rng.random() < .58 else 'passage'
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(*pairs.batch(ids, view))
            objective(logits, labels[ids], groups, slots, shape).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            scheduler.step()
        print(f'RuBERT epoch {epoch + 1}/{epochs}', flush=True)
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix('.tmp')
    save_file({key: value.detach().contiguous().cpu() for key, value in model.state_dict().items()}, str(temporary))
    temporary.replace(checkpoint)
    return model


# Смешивание скоров

def standardize(frame, scores):
    values = pd.Series(np.asarray(scores, dtype=float), index=frame.index)
    groups = values.groupby(frame['query'], sort=False)
    return ((values - groups.transform('mean')) / groups.transform('std').fillna(0).clip(lower=1e-6)).to_numpy()


def run(root, submission_file, work, threads, *, train=False, cache=None):
    root, work = Path(root), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision('high')
    model_dir = work / 'rubert-base'
    ranker_path = work / 'ndcg_lsa_topic.cbm'
    encoder_path = work / 'base-fit' / 'cross.safetensors'
    if not train and not (ranker_path.is_file() and encoder_path.is_file()):
        raise SystemExit(f'Поместите веса в {work} или запустите solution.py с --train.')
    rows = load_features(root, threads, cache or work / 'features.pkl')
    test = rows[rows.label < 0]

    values = lexical_features(root, rows, work, threads)
    ranker = CatBoostRanker()
    if train:
        ranker = fit_ranker(rows, values, 640, threads)
        ranker.save_model(ranker_path)
        prepare_encoder(model_dir)
    else:
        ranker.load_model(ranker_path)
    lexical = standardize(test, ranker.predict(values.loc[test.index, ranker.feature_names_]))
    del values

    tokens = input_tokens(root, work, rows, model_dir, threads)
    if train:
        model = fit_encoder(rows, tokens, model_dir, encoder_path)
    else:
        model = CrossEncoder(model_dir).cuda()
        model.load_state_dict(load_file(str(encoder_path)))
    views = predict_encoder(model, TokenPairs(tokens), test.index.to_numpy(), batch=288)
    # сложить три стандартизированных скора с весами итоговой отправки
    scores = (0.44999999999999996 * lexical + 0.22000000000000003 * standardize(test, views['lead'])
              + 0.33 * standardize(test, views['passage']))
    # сохранить скоры в порядке строк objects.csv
    with Path(submission_file).open('w', encoding='utf-8', newline='') as target:
        out = csv.writer(target)
        out.writerow(('ObjectId', 'Score'))
        out.writerows(zip(test['object'], scores, strict=True))


def main():
    parser = argparse.ArgumentParser(description='VK MARCO reranking')
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('--submission_file', type=Path, required=True)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--threads', type=int, default=THREADS)
    parser.add_argument('--upgrade_dir', type=Path, default=Path(__file__).parent / 'data' / 'upgrade')
    parser.add_argument('--train', action='store_true', help='обучить обе модели и записать сабмишн')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads должен быть положительным')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

    start = timer()
    run(args.data_dir, args.submission_file, args.upgrade_dir, args.threads,
        train=args.train, cache=args.cache)
    print(f'finished, elapsed = {timer() - start:.3f}', flush=True)


if __name__ == '__main__':
    main()
