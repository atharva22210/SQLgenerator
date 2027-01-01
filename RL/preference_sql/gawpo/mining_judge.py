"""Native two-fixture acceptance for unrestricted and refreshed preferences."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import modal
from sqlglot.errors import SqlglotError

from RL.baseline_goldilocks.common import TOKENIZER,volume
from RL.balanced_opd.dataset import REASONING_CAPS
from RL.full_cycle.plan import CAPS
from RL.verifier.launch import image
from .mine import MOUNT,PAYLOAD,candidate_panel

app=modal.App('sqlgen-gawpo-native-verification')
BINDING={'mysql_error_1054','mysql_error_1146','mysql_error_1109','mysql_error_1051'}
MALFORMED={'mysql_parse_error','missing_or_multiple_final_sql','ambiguous_response_tags',
           'missing_date_interval','mysql_error_1064','mysql_error_1149'}


def unpack(tokenizer,ids):
    from RL.verifier.policy import extract_sql,UnsafeSQL

    if not ids:
        return None
    text=tokenizer.decode(ids[:-1] if ids[-1]==0 else ids,skip_special_tokens=False)
    try:
        return extract_sql(text)[0]
    except UnsafeSQL:
        return None


def exact_structure(sql,reference):
    """Conservative semantic confirmation for native-correct free responses."""
    from sqlglot import exp
    from sqlglot.errors import SqlglotError
    from RL.preference_sql.contrast.pairing import query_ast

    try:
        a,b=[query_ast(r) for r in (sql,reference)]
    except (ValueError,SqlglotError,AttributeError,RecursionError):
        return False
    # Harmless output aliases are allowed if neither query references them.
    for query in (a,b):
        used={x.name.casefold() for node in query.walk() if isinstance(node,(exp.Order,exp.Group,exp.Having))
              for x in node.find_all(exp.Column)}
        fields=query.args.get('expressions')
        if fields:
            query.set('expressions',[p.unalias() if not p.alias or p.alias.casefold() not in used else p for p in fields])
    return a.sql(dialect='mysql',normalize=True,comments=False)==b.sql(dialect='mysql',normalize=True,comments=False)


def demonstration(tokenizer,case,budget):
    """Build a native-verifiable reference with a concise SQL-specific plan."""
    from sqlglot import exp
    from RL.preference_sql.contrast.pairing import query_ast

    head=f'<budget>{budget}</budget>\n'
    node=query_ast(case['reference_sql'])
    if budget!='zero':
        tables=list(dict.fromkeys(t.name for t in node.find_all(exp.Table)))
        names=', '.join(tables[:3])
        verbs=[label for key,label in (
            ('joins','join the related records'),('where','apply the requested filters'),
            ('group','group the rows'),('having','filter the groups'),('order','sort the result'),
            ('limit','keep the requested number of rows')) if node.args.get(key)]
        if node.find(exp.AggFunc):verbs.append('compute the requested aggregate')
        thought=f'Read {names}.'+(' Then '+', '.join(verbs)+'.' if verbs else ' Return the requested columns.')
        head+=f'<think>\n{thought}\n</think>\n'
    head+='<sql>\n'
    encoded=tokenizer.encode(head+case['reference_sql']+'\n</sql>',add_special_tokens=False)
    sql_start=next(i for i,(_,stop) in enumerate(encoded.offsets) if stop>len(head))
    return encoded.ids+[0],sql_start


def decision_position(tokenizer,ids):
    from RL.preference_sql.contrast.pairing import SQL

    txt=tokenizer.decode(ids[:-1],skip_special_tokens=False)
    match=SQL.search(txt)
    if not match:
        return 0
    start=match.start(1)+len(match[1])-len(match[1].lstrip())
    encoded=tokenizer.encode(txt,add_special_tokens=False)
    return next((i for i,(_,stop) in enumerate(encoded.offsets) if stop>start),0)


@app.cls(image=image.add_local_file(str(PAYLOAD),str(MOUNT)),cpu=6,memory=10240,
         timeout=450,startup_timeout=900,volumes={'/vol':volume},block_network=True,
         scaledown_window=240,max_containers=8,retries=0)
class MiningJudge:
    lane: int=modal.parameter()
    lanes: int=modal.parameter()
    limit: int=modal.parameter(default=0)
    focused: str=modal.parameter(default='[]')
    fixed_round: str=modal.parameter(default='')

    @modal.enter()
    def setup(self):
        from transformers import PreTrainedTokenizerFast
        from RL.verifier import service
        from RL.verifier.service import Limits,Verifier
        from RL.verifier.policy import equal,typed_row
        from .settings import OUTPUT

        volume.reload()
        data=MOUNT.read_bytes()
        bundle=json.loads(gzip.decompress(data))
        # Store the large refresh deck as a volume artifact, not class
        # parameters. Class bindings have a small platform metadata limit.
        fixed=[]
        if self.fixed_round:
            path=OUTPUT/'blocks'/self.fixed_round/'selection.json'
            fixed=json.loads(path.read_text())['pairs']
        focus=[r['example_id'] for r in fixed] if fixed else json.loads(self.focused)
        panel=candidate_panel(bundle,self.lane,self.lanes,self.limit,focus)
        self.prompts={row['example']:row for row in panel}
        ids=self.prompts.keys()
        self.cases={r['example_id']:r for r in bundle['rows'] if r['example_id'] in ids}
        cases=list(self.cases.values())
        twins=[r for r in bundle['alternates'] if r['example_id'].removesuffix(':alt') in ids]
        self.fixed={r['example_id']:r for r in fixed if r['example_id'] in ids}
        self.tokenizer=PreTrainedTokenizerFast.from_pretrained(TOKENIZER,local_files_only=True)
        self.scratch=TemporaryDirectory()
        service.ROW_ERRORS=service.ROW_ERRORS|{1051,1583}
        self.engine=Verifier(cases+twins,Path(self.scratch.name),Limits(workers=10,max_rows=1000))
        self.active=set(ids)
        rejected=Counter()
        for case in cases+twins:
            eid=case['example_id']
            ref=self.engine.references.get(('train',eid))
            expected=case['expected']
            if ref is None:
                rejected[self.engine.unavailable.get(('train',eid),'missing_reference')]+=1
                self.active.discard(eid.removesuffix(':alt'))
                continue
            oracle=dict(columns=len(expected[0]) if expected else ref['result']['columns'],
                        rows=[typed_row(tuple(r)) for r in expected])
            if not equal(oracle,ref['result'],ref['ordered'],ref['order_indices']):
                self.active.discard(eid.removesuffix(':alt'))
                rejected['native_oracle_mismatch']+=1
        self.receipt=dict(sha256=sha256(data).hexdigest(),planned=len(ids),active=len(self.active),
                          rejected=dict(rejected),mysql=self.engine.mysql_version,fixtures=len(self.engine.fixtures))

    @modal.method()
    def ready(self):
        return self.receipt

    def judge(self, requests):
        from RL.external_source_profile.final_business.profile import guarded_batch
        from SFT.sql_finetuning.qwen_sft.completion import score_completion

        tok=self.tokenizer
        prepared={}
        for k,e,b,ids in requests:
            tx=tok.decode(ids[:-1] if ids[-1]==0 else ids,skip_special_tokens=False)
            scores=score_completion(tx,b,'sql','eos' if ids[-1]==0 else 'limit',tok,budget_caps=REASONING_CAPS)
            prepared[k]=(e,tx,dict(formatted=scores['format_adherent'],adherent=scores['length_adherent']))
        accepted={}
        for offset in range(0,len(requests),48):
            chunk=requests[offset:offset+48]
            items=[]
            for k,*_ in chunk:
                e,txt,_=prepared[k]
                for side,suffix in enumerate(('',':alt')):
                    items.append(dict(example_id=e+suffix,rollout_id=str(side)+'/'+k,response=txt))
            results=guarded_batch(self.engine,items,'train')
            for i in range(0,len(results),2):
                pair=results[i:i+2]
                k=pair[0]['rollout_id'].split('/',1)[1]
                accepted[k]=tuple(dict(reward=r['reward'],reason=r['failure_reason'],**prepared[k][2]) for r in pair)
        return accepted

    @modal.method()
    def grade(self,groups,provenance):
        """Verify both fixture populations, then label actual SQL decisions."""
        from RL.preference_sql.contrast.pairing import unscored_pair
        from RL.preference_sql.localized.pairs import edit_pair
        from .coverage import classify

        tok=self.tokenizer.backend_tokenizer
        active=[g for g in groups if g['example'] in self.active]
        queries=[]
        for group in active:
            eid=group['example']
            if self.prompts[eid]['budget']!=group['budget']:
                raise ValueError('Rollout changed thinking budget')
            unique=set()
            for i,ids in enumerate(group['answers']):
                if ids and ids[-1]==0 and tuple(ids) not in unique:
                    unique.add(tuple(ids))
                    queries.append((f'{eid}/{i}',eid,group['budget'],ids))
        graded=self.judge(queries)
        proposed=[]
        natural_replay=[]
        reports=Counter(groups=len(groups),samples=sum(len(g['answers']) for g in groups),native_queries=len(queries)*2)
        for g in active:
            eid=g['example']
            case=self.cases[eid]
            chances=[]
            positives=[]
            semantic,syntax=[],[]
            for i,ids in enumerate(g['answers']):
                proof=graded.get(f'{eid}/{i}')
                if not proof or not all(x['formatted'] and x['adherent'] for x in proof):
                    continue
                sql=unpack(tok,ids)
                native=[x['reward'] for x in proof]
                if native==[1,1] and sql and exact_structure(sql,case['reference_sql']):
                    positives.append((i,ids,sql))
                if native!=[0,0]:
                    continue
                reasons=[x['reason'] for x in proof]
                if all(r=='execution_result_mismatch' or r in BINDING for r in reasons) and sql:
                    semantic.append((i,ids,sql,reasons))
                elif all(r in MALFORMED for r in reasons):
                    syntax.append((i,ids,sql,reasons))
            if positives:
                i,ids,sql=min(positives,key=lambda x:len(x[1]))
                natural_replay.append(dict(example_id=eid,prompt_ids=case['prompt_ids'],context_ids=ids,
                    budget=g['budget'],style=case['style'],family=case['family'],family_id=case['family_id'],
                    native=[1,1],bucket='replay',positive_draw=i,provenance=provenance))
            fixed=self.fixed.get(eid)
            for rank,bad_ids,bad_sql,reasons in (semantic+syntax[:1])[:5]:
                if fixed:
                    good_ids,good_sql,good_start,origin=(fixed['chosen_ids'],fixed['chosen_sql'],
                                                         fixed['chosen_start'],fixed['chosen_source'])
                elif positives:
                    _,good_ids,good_sql=min(positives,key=lambda x:len(x[1]))
                    good_start=decision_position(tok,good_ids)
                    origin='natural'
                else:
                    try:
                        draft=unscored_pair(tok,case,g,dict(ids=bad_ids,draw=rank,truncated=False,
                                                         adherent=True,formatted=True))
                        repaired=edit_pair(draft,tok) if draft else None
                    except (ValueError,SqlglotError,AttributeError,RecursionError):
                        repaired=None
                    if repaired:
                        good_ids,good_sql,good_start=(repaired['chosen_ids'],repaired['chosen_sql'],repaired['chosen_start'])
                        origin='minimal_repair'
                    else:
                        good_ids,good_start=demonstration(tok,case,g['budget'])
                        good_sql=case['reference_sql']
                        origin='verified_reference'
                if len(good_ids)>CAPS[g['budget']] or not good_start:
                    continue
                if origin=='verified_reference':
                    from SFT.sql_finetuning.qwen_sft.completion import score_completion
                    text=tok.decode(good_ids[:-1],skip_special_tokens=False)
                    bounds=score_completion(text,g['budget'],'sql','eos',self.tokenizer,budget_caps=REASONING_CAPS)
                    if not bounds['format_adherent'] or not bounds['length_adherent']:
                        continue
                try:
                    family,events=classify(bad_sql,good_sql)
                except (ValueError,SqlglotError,AttributeError,RecursionError):
                    continue
                if family=='unclassified':
                    continue
                row=dict(example_id=eid,budget=g['budget'],style=case['style'],family=case['family'],
                         family_id=case['family_id'],prompt_ids=case['prompt_ids'],chosen_ids=good_ids,
                         rejected_ids=bad_ids,chosen_sql=good_sql,rejected_sql=bad_sql,chosen_start=good_start,
                         rejected_start=decision_position(tok,bad_ids),sample_mode='decision_prefix' if provenance['prefix_conditioned'] else 'free',chosen_source=origin,
                         native_proof=dict(chosen=[1,1],rejected=[0,0],rejected_reasons=reasons),
                         primary=family,changes=events,negative_draw=rank,bucket='paired',provenance=provenance)
                chances.append(row)
            # Keep alternatives internally so balancing can turn a multi-error
            # prompt into one useful verified choice without duplicating it.
            chosen_order={'natural':0,'minimal_repair':1,'archived_verified':2,'verified_reference':3}
            chances.sort(key=lambda r:(r['primary'] in ('syntax','multiple_families'),len(r['changes']),
                                       chosen_order[r['chosen_source']],r['negative_draw']))
            proposed.extend(chances[:3])
        need=[(str(i),r['example_id'],r['budget'],r['chosen_ids']) for i,r in enumerate(proposed)
              if r['chosen_source']=='minimal_repair']
        final=self.judge(need)
        accepted=[]
        for i,r in enumerate(proposed):
            if r['chosen_source'] in ('natural','verified_reference','archived_verified'):
                accepted.append(r)
            elif all(g['reward']==1 and g['formatted'] and g['adherent'] for g in final[str(i)]):
                accepted.append(r)
        reports.update(eligible_examples=len({r['example_id'] for r in accepted}),positives=len(natural_replay))
        return dict(pairs=accepted,replay=natural_replay,counts=dict(reports))

    @modal.exit()
    def close(self):
        if hasattr(self,'engine'):self.engine.close()
        if hasattr(self,'scratch'):self.scratch.cleanup()
