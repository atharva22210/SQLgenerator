"""Render a single completed 1F result offline beside its raw JSON."""
import json
from pathlib import Path
import sys

import plotly.graph_objects as go
from torch.utils.tensorboard import SummaryWriter


def build(path):
    """Validate measured updates and write HTML and TensorBoard series."""
    data = json.loads(path.read_text())
    partial = isinstance(data, list)
    rows = data if partial else data['history']
    steps = list(range(1, len(rows)+1))
    if not rows or len(rows)>10 or (not partial and len(rows) != 10):
        raise ValueError('Incomplete profile')
    for step, row in zip(steps, rows):
        if (row['optimizer_update'], row['policy_version'], row['responses'], row['tensors']) != (
                step, step-1, 512, 123) or row['generated_tokens'] <= 0:
            raise ValueError(f'Unexpected rollout at update {step}')
        if ('update_kl' in row) != (step % 5 == 0):
            raise ValueError('Unexpected monitoring cadence')

    # Each component is exclusive. CPU scoring overlaps generation and only
    # its unfinished work contributes to the wait after generation.
    stages = dict(generation_s='Generation', wait_s='Verifier wait', train_s='Training',
                  refresh_s='Weight refresh', checkpoint_s='Checkpoint / restore', logging_s='Logging')
    if partial and 'logging_s' not in rows[-1]:
        # Live history is written before its own upload finishes.
        del stages['logging_s']
    total = sum(r['step_s'] + (r['logging_s'] if 'logging_s' in stages else 0) for r in rows)
    token_key = 'sampled_tokens' if 'sampled_tokens' in rows[0] else 'generated_tokens'
    tokens = sum(r[token_key] for r in rows)
    share = sum(r['generation_s'] for r in rows)/total
    html = [f"""<!doctype html><meta charset=utf-8><title>1F · A10 profile</title>
    <style>body{{max-width:1060px;margin:40px auto;padding:0 4%;font:17px/1.5 system-ui;color:#17324d}}
    h2{{margin:36px 0 0}}p{{margin:6px 0}}strong{{color:#07685b}}</style>
    <small>1F &nbsp; / &nbsp; ONE A10 &nbsp; / &nbsp; {len(rows)*64} QUESTIONS × 8 ANSWERS</small>
    <h1>Where does each RL update spend its time?</h1>
    <strong>{total/len(rows):.2f} seconds per update · {share:.1%} generating · {tokens/total:,.0f} generated tokens per second across the loop</strong>
    <p>{"Partial run · excludes logging and startup." if partial else "Includes logging and the restore test. Excludes startup."} Hover for exact values.</p>"""]

    def chart(title, note, axis, fields, stacked=False):
        fig = go.Figure()
        for field, label in fields.items():
            values = [r[field] for r in rows]
            if stacked:
                fig.add_bar(x=steps, y=values, name=label)
            else:
                fig.add_scatter(x=steps, y=values, name=label, mode='lines+markers')
        fig.update_layout(template='plotly_white', barmode='stack', height=390,
                          xaxis=dict(title='Optimizer update', dtick=1), yaxis_title=axis,
                          hovermode='x unified', legend=dict(orientation='h', y=1.15),
                          margin=dict(t=65,b=60), colorway=['#1464a5','#df8016','#148478','#8445ac','#be4144','#566779'])
        html.append(f'<h2>{title}</h2><p>{note}</p>')
        html.append(fig.to_html(full_html=False, include_plotlyjs=len(html)==2, config=dict(displayModeBar=False)))

    chart('Time spent per update', 'Updates 5 and 10 include extra scoring and a save. Update 5 also tests recovery.',
          'Elapsed time (seconds)', stages, True)
    chart('How much verification was left?', 'CPU work starts during generation. Only the orange line adds time after generation, including communication.',
          'Time (seconds)', dict(verifier_s='CPU scoring time', wait_s='Wait after generation'))
    chart('How much text did we generate?', 'Each point covers 512 answers. Longer answers can slow down an update.',
          'Generated tokens', {token_key:'Answer tokens'})
    chart('Does the learner agree with the sampler?', 'A ratio of 1 means equal probability for the sampled token, before training.',
          'Learner probability / sampler probability', dict(ratio_mean='Mean',ratio_p01='1st percentile',ratio_p99='99th percentile'))
    chart('Which groups provided a reward difference?', 'Each bar covers fully scored questions. A mixed group contains both correct and incorrect answers.',
          'Fraction of questions', dict(all_correct='All correct',mixed_fraction='Mixed',all_wrong='All wrong'), True)
    if 'length_stops' in rows[0]:
        chart('Which answers hit the limit?', 'Each budget covers 128 answers per update. Total caps include reasoning, SQL, formatting and EOS.',
              'Answers reaching the cap', dict(cap_hits_zero='Zero · 256',cap_hits_low='Low · 311',
                                               cap_hits_medium='Medium · 335',cap_hits_high='High · 768'), True)
        chart('Did verification need intervention?', 'A recovered retry retains its score. An unresolved answer excludes its entire group of eight.',
              'Count per update', dict(verification_retry_count='Retries',retry_success_count='Recovered',
                                       unresolved_error_count='Unresolved answers',excluded_group_count='Groups excluded'))
        codes = sorted({k for r in rows for k in r if k.startswith('mysql_error_')})
        html.append('<h2>Verifier totals</h2><p>Counts cover all sampled answers before exclusions.</p>')
        for key in ['invalid_sql_count','length_stops','incomplete_at_cap','complete_at_cap',
                    'verification_retry_count','retry_success_count','unresolved_error_count',
                    'excluded_group_count','trained_answers'] + codes:
            label = {'complete_at_cap':'Correct tagged answers at cap','invalid_sql_count':'Invalid or unsafe SQL'}.get(key,key.replace('_',' ').capitalize())
            html.append(f'<p>{label} <strong>{sum(r.get(key,0) for r in rows)}</strong></p>')
    html.append(f'<p><a href="{path.name}">Raw measurements</a></p>')
    path.with_name('index.html').write_text('\n'.join(html))
    with SummaryWriter(str(path.parent/'events')) as writer:
        for step, row in zip(steps, rows):
            for key, value in row.items():
                if key != 'optimizer_update':
                    writer.add_scalar(key, value, step)


if __name__ == '__main__':
    build(Path(sys.argv[1]))
