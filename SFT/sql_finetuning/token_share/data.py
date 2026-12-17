"""Bind the agreement audit to unchanged encoded SQL training rows."""
import hashlib
import json
from pathlib import Path

from pretraining_experiments.qwen_sql_teacher.core import fingerprint
from training.token_mixture import TokenShareSampler

AUDIT = '/vol/sft/sft-prep-20261206-v1/qwen_teacher/qwen-coder7b-full-c200/audits/high-train-7d023470df64d55b/summary.json'


def retained_high_ids(summary_path):
    """Return passing source IDs only after verifying every audit journal.

    The immutable audit is the selection mask. No source Parquet or prompt is
    rewritten. Errors and result disagreements are excluded from this new run.
    """
    path = Path(summary_path)
    summary = json.loads(path.read_text())
    if not summary['complete'] or not summary['full_bin'] or summary['total'] != 13110:
        raise ValueError('Expected the complete finalized-high audit')
    source_manifest = Path(summary['identity']['source'])/'tokenized/manifest.json'
    if hashlib.sha256(source_manifest.read_bytes()).hexdigest() != summary['identity']['manifest_sha256']:
        raise ValueError('Audit source manifest changed')
    records = []
    for shard in sorted((path.parent/'rows').glob('*.json')):
        saved = json.loads(shard.read_text())
        if fingerprint(saved['records']) != saved['sha256']:
            raise ValueError('Audit journal checksum differs')
        records.extend(saved['records'])
    if len(records) != summary['total'] or len({r['source_id'] for r in records}) != len(records):
        raise ValueError('Audit is incomplete or has duplicate source IDs')
    selected = {r['source_id'] for r in records
                if r['comparison']['status']=='compared' and r['comparison']['equal']}
    if len(selected) != summary['matches'] or len(selected) != 7454:
        raise ValueError('Unexpected passing high count')
    return selected, summary


def verified_high_selection(summary_path, sql_root):
    """Bind an audit's passing IDs to the unchanged trace shards in a release."""
    selected, audit = retained_high_ids(summary_path)
    manifest = json.loads((Path(sql_root)/'manifest.json').read_text())
    if manifest['trace_manifest_sha256'] != audit['identity']['manifest_sha256']:
        raise ValueError('Training release does not descend from audited traces')
    original = json.loads((Path(audit['identity']['source'])/'tokenized/manifest.json').read_text())
    for name in original['buckets']['sql/train/high']['files']:
        if manifest['files'][name] != original['files'][name]:
            raise ValueError('High shard differs from audited release')
    return selected, audit


def filter_high_traces(sql_root, traces, summary_path):
    """Filter only high targets, leaving the original sampling algorithm intact.

    traces maps example IDs to encoded rows. Return a new dictionary and audit
    evidence; low/medium rows remain identical objects. Direct SQL is a separate
    pool, so removing a high target does not remove its zero-thinking variant.
    """
    selected, audit = verified_high_selection(summary_path, sql_root)
    high_ids = {r['source_id'] for r in traces.values() if r['budget']=='high'}
    if len(high_ids) != audit['total'] or not selected <= high_ids:
        raise ValueError('Audited IDs do not match high training pool')
    retained = {k:r for k,r in traces.items() if r['budget']!='high' or r['source_id'] in selected}
    evidence = dict(audit_sha256=hashlib.sha256(Path(summary_path).read_bytes()).hexdigest(),
                    selected_high_sha256=fingerprint(sorted(selected)),
                    counts={b:sum(r['budget']==b for r in retained.values()) for b in ('low','medium','high')})
    return retained, evidence


def build_sampler(settings, sql_root, traces, direct, abstention):
    """Build seven independent token buckets using the approved 95/5 mixture.

    Zero gets 25% of SQL tokens. Low/medium/high divide the remaining SQL share
    in proportion to retained example counts. Abstention's three budgets divide
    its token share equally. This is input-token allocation, not loss weighting.
    """
    selected, audit = verified_high_selection(settings['audit_summary'], sql_root)
    pools = {'sql/zero':list(direct.values())}
    for budget in ('low','medium','high'):
        rows = [r for r in traces if r['budget']==budget]
        if budget == 'high':
            if len(rows) != audit['total'] or not selected <= {r['source_id'] for r in rows}:
                raise ValueError('Audited IDs do not match high training pool')
            rows = [r for r in rows if r['source_id'] in selected]
        pools['sql/'+budget] = rows
    total = sum(len(pools['sql/'+b]) for b in ('low','medium','high'))
    sql_fraction = settings['sql_fraction']
    zero_fraction = settings['zero_sql_fraction']
    shares = {'sql/zero':sql_fraction*zero_fraction}
    for budget in ('low','medium','high'):
        shares['sql/'+budget] = sql_fraction*(1-zero_fraction)*len(pools['sql/'+budget])/total
    for budget in ('zero','low','medium'):
        key = 'abstention/'+budget
        pools[key] = list(abstention['abstention',budget].values())
        shares[key] = (1-sql_fraction)/3
    sampler = TokenShareSampler(pools, shares)
    evidence = dict(shares=shares, counts={k:len(v) for k,v in pools.items()},
                    audit_sha256=hashlib.sha256(Path(settings['audit_summary']).read_bytes()).hexdigest(),
                    selected_high_sha256=fingerprint(sorted(selected)), sampler_identity=sampler.identity)
    return sampler, evidence
