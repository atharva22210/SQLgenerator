"""Replay parser failures on the CPU, returning reason counts only."""
from collections import Counter
import json
from pathlib import Path
import modal
from RL.verifier.launch import image, volume
from RL.external_source_profile.final_business.settings import ROOT

app = modal.App('sqlgen-1f-parser-audit')


@app.function(image=image, volumes={'/vol':volume}, timeout=180, scaledown_window=2)
def audit():
    """Check previously unavailable answers against the current strict guard."""
    from RL.verifier.policy import extract_sql, guard
    from sqlglot.errors import SqlglotError
    import sqlglot
    counts = Counter()
    for path in sorted((ROOT/'scored').glob('*.json')):
        for group in json.loads(path.read_text()):
            if group['split'] != 'train':
                continue
            for a in group['samples']:
                if a['reward'] is not None:
                    continue
                try:
                    sql = extract_sql(a['response'])[0]
                    guard(sql)
                    reason = 'guard_pass'
                except (ValueError, SqlglotError) as error:
                    reason = type(error).__name__
                    if str(error)=='missing_date_interval':
                        reason = str(error)
                except (RecursionError, AttributeError) as error:
                    reason = type(error).__name__
                    try:
                        sqlglot.parse_one(sql,read='mysql',error_level=sqlglot.ErrorLevel.IMMEDIATE)
                    except SqlglotError:
                        reason += '_confirmed_parse_error'
                    except (RecursionError, AttributeError):
                        reason += '_unconfirmed'
                counts[str(a['failure_reason'])+' / '+reason]+=1
    return dict(counts)


@app.local_entrypoint()
def main():
    """Archive aggregate evidence without copying private SQL."""
    result = audit.remote()
    print(result)
    Path('artifacts/rl/1f/diagnostics/parser.json').write_text(json.dumps(result))
