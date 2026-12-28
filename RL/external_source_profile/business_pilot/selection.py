"""Rank compact business prompts using the measured SFT-1 training distribution."""

from collections import Counter
import json
from pathlib import Path
import shutil

from RL.data_preparation.final_export import load_student_configuration, prompt_record
from RL.external_source_profile.prepare import overlap_report, read_rows
from RL.external_source_profile.training_baseline import summarize
from RL.gretel_rl_final.selection import CandidateOverlap
from .sources import NAMES, save


def order(row):
    """Favor both a 71-token prompt and four columns, with stable tie-breaking."""
    return (abs(row['prompt_tokens']-71)+6*abs(row['columns']-4),
            abs(row['prompt_tokens']-71), row['source_id'])


def stage(downloads, tokenizer_dir, output):
    """Tokenize compact prompt schemas and copy only the small pilot fixture pool."""
    tokenizer, _ = load_student_configuration(tokenizer_dir)
    (output/'fixtures').mkdir(parents=True, exist_ok=True)
    ingestion = json.loads((downloads/'ingestion.json').read_text())
    for source in NAMES:
        candidates = []
        for row in read_rows(downloads/(source+'.jsonl')):
            packed = prompt_record(dict(row, mysql_schema=row['prompt_schema']), tokenizer)
            candidates.append(dict(packed, mysql_schema=row['mysql_schema'], verifier_split='validation'))
        ingestion[source]['eligible_shape'] = summarize(candidates)
        retained = sorted(candidates, key=order)[:420]
        ingestion[source]['prescreen_pool'] = len(retained)
        for key in sorted({row['fixture'] for row in retained}):
            name = key+'.jsonl.gz'
            shutil.copyfile(downloads/'fixtures'/name, output/'fixtures'/name)
        save(output/(source+'.jsonl'), retained)
    (output/'ingestion.json').write_text(json.dumps(ingestion, indent=2)+'\n')


def select(inputs, deadline, limit=144):
    """Select novel rows after a fresh scan and remove within-panel duplicates."""
    rows = [row for source in NAMES for row in read_rows(inputs/(source+'.jsonl'))]
    audit = overlap_report(rows, deadline)
    blocked = set(audit['excluded_source_ids'])
    reports = {}
    selected = {}
    for source in NAMES:
        pool = [r for r in rows if r['source']==source]
        eligible = [r for r in pool if r['source_id'] not in blocked and r['context_eligible']]
        intra = CandidateOverlap({r['source_id']:r['question'] for r in eligible})
        kept = []
        domain_counts = Counter()
        for row in sorted(eligible, key=order):
            if row['source_id'] in intra.hits:
                continue
            if source == NAMES[0] and domain_counts[row['domain']] >= 8:
                continue
            kept.append(row)
            domain_counts[row['domain']] += 1
            intra.observe(row['question'], row['source_id'])
            if len(kept) == limit:
                break
        selected[source] = kept
        reports[source] = dict(summarize(kept), overlap_excluded=sum(r['source_id'] in blocked for r in pool),
                               pool=len(pool), eligible_after_overlap=len(eligible),
                               distinct_domains=len(domain_counts))
    return selected, reports, audit


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('downloads',type=Path)
    parser.add_argument('tokenizer',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    stage(args.downloads,args.tokenizer,args.output)
