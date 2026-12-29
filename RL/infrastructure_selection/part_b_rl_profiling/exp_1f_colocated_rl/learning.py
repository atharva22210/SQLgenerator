"""Render learning signals from a completed 1F result, without replaying training."""
import json
from pathlib import Path
import sys
import plotly.graph_objects as go


def build(path):
    """Read the measured history in result.json and write an adjacent offline page."""
    rows = json.loads(path.read_text())['history']
    page = ["""<!doctype html><meta charset="utf-8"><title>1F · Learning signals</title>
<style>body{max-width:980px;margin:40px auto;padding:0 4%;font:17px/1.55 system-ui;color:#18334b}
h1,h2{line-height:1.2}h2{margin-top:40px}a{color:#07665d}p{max-width:82ch}</style>
<a href="index.html">← Runtime and verifier plots</a>
<h1>How much did the policy change?</h1>
<p>1F · 10 updates · 640 different training questions · 5,112 answers used.
The peak learning rate was 0.000001 and the KL coefficient was 0.01.
Each update used fresh questions. No fixed validation set was scored.</p>"""]

    def plot(title, note, unit, fields, scale=1, sparse=False):
        fig = go.Figure()
        for key, name in fields.items():
            # Only two updates were rescored. Missing observations are not zero.
            points = [(r['optimizer_update'], r[key]*scale) for r in rows if key in r]
            fig.add_scatter(x=[s for s,_ in points], y=[v for _,v in points], name=name,
                            mode='markers' if sparse else 'lines+markers', marker_size=9)
        fig.update_layout(template='plotly_white', height=340, hovermode='x unified',
                          xaxis=dict(title='Optimizer update',dtick=1,range=[.6,10.4]),
                          yaxis=dict(title=unit,rangemode='tozero',tickformat='.3~g'),
                          showlegend=len(fields)>1,legend=dict(orientation='h',y=1.18),
                          colorway=['#1266a0','#bc5907','#128171'],margin=dict(t=55,b=60))
        page.append(f'<h2>{title}</h2><p>{note}</p>')
        page.append(fig.to_html(full_html=False,include_plotlyjs=len(page)==2,
                                config=dict(displayModeBar=False)))

    plot('Distance from the starting model','Sampled KL before each update against the frozen SFT policy. A rising value means the policy is drifting. It cannot tell us whether SQL improved.',
         'Estimated KL (nats per token)',dict(reference_kl='Reference KL'))
    plot('Change caused by one optimizer step','We rescored the same tokens before and after updates 5 and 10 only. These two measurements isolate movement during a single update.',
         'Estimated KL (nats per token)',dict(update_kl='Step KL'),sparse=True)
    plot('Learning rate','The first step used half the peak rate. The rest used the peak.',
         'Learning rate',dict(learning_rate='Learning rate'))
    plot('Gradient size before clipping','The threshold was 1.0. No gradient was clipped. AdamW also uses its running state, so this is not the change in weights.',
         'Gradient L2 norm',dict(raw_gradient_norm='Gradient norm'))
    plot('How often did clipping matter?','The ratio compares learner and sampler probabilities before the optimizer step. Only some tokens beyond the 0.8–1.2 range change the objective. This does not measure the size of the subsequent update.',
         'Share of trained tokens (%)',dict(outside_clip='Outside range',clip_fraction='Objective clipped'),100)
    plot('SQL correctness and learning signal','Correct answers are counted before advantage normalization. A mixed group has both successes and failures among eight answers. Only mixed groups provide a relative reward signal.',
         'Share (%)',dict(mean_reward='Correct answers',mixed_fraction='Mixed groups',all_correct='All-correct groups'),100)
    plot('Token uncertainty','Higher entropy means the model spreads probability across more next tokens. Compare on fixed prompts before concluding that diversity has changed.',
         'Entropy (nats per token)',dict(entropy_nats='Entropy'))
    plot('Thinking-budget adherence','Share of generated answers meeting the thinking-length rule. This is separate from SQL correctness.',
         'Answers (%)',dict(adherent='Length adherence'),100)
    path.with_name('learning.html').write_text('\n'.join(page))


if __name__ == '__main__':
    build(Path(sys.argv[1]))
