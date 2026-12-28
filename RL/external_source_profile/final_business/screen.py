"""Reuse provenance-bound pilot evidence and apply the normal MySQL/JEV gates."""

import json

import sqlglot
from sqlglot import exp

from RL.baseline_goldilocks.common import write_json
from RL.gretel_rl_final.validation import digest, targeted_mutations
from RL.verifier.service import sha

from .prepare import ORIGINAL_EXPERIMENT


def mutations(row):
    """Supply a meaningful wrong-column query for plain single-table projections."""
    query = row['reference_sql']
    standard = targeted_mutations(query)
    if standard or row['curriculum'] != 'projection' or row['tables'] != 1:
        return standard
    tree = sqlglot.parse_one(query,read='mysql')
    if not isinstance(tree,exp.Select) or not all(isinstance(node.unalias(),exp.Column) for node in tree.selects):
        return standard
    ddl = sqlglot.parse_one(row['mysql_schema'],read='mysql')
    alternatives = [field.name for field in ddl.this.expressions if isinstance(field,exp.ColumnDef)]
    first = tree.selects[0].unalias()
    used = {column.name.casefold() for column in tree.find_all(exp.Column)}
    result = []
    for column in alternatives:
        if column.casefold() in used:
            continue
        changed = tree.copy()
        changed.selects[0].unalias().set('this',exp.to_identifier(column,quoted=True))
        result.append(dict(family='projection_wrong_column',sql=changed.sql(dialect='mysql')))
        if len(result)==2:
            break
    return result


def pilot_caches(root, rows):
    """Reseed exact caches into the new split namespace without running old queries.

    The ordinary verifier still checks the physical fixture hash, SQL, server,
    limits, and returned-result digest before accepting a rekeyed cache.
    """
    wanted = {(r['source'],r['example_id']):r for r in rows}
    sources = {row['source'] for row in rows}
    count = dict(typed=0, strength=0)
    for source in sources:
        pilot = ORIGINAL_EXPERIMENT/source
        for folder,pattern,kind in [('references','*/*.json','typed'),
                                   ('gretel_final_validation/strength','*.json','strength')]:
            for path in (pilot/folder).glob(pattern):
                value = json.loads(path.read_text())
                identity = value['identity']
                row = wanted.get((source,identity.get('example_id')))
                if not row or row['reference_sql']!=identity.get('reference_sql'):
                    continue
                if kind=='typed' and value.get('result_sha256')!=sha(json.dumps(value['result'],sort_keys=True)):
                    continue
                identity['split'] = row['verifier_split']
                key = digest(identity)
                dest = (root/folder/identity['split'] if kind=='typed' else root/folder)/(key+'.json')
                if not dest.exists():
                    write_json(dest,value)
                    count[kind] += 1
    return count
