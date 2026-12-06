"""Build a standalone readable PDF from audited frozen-output statistics.
Run analyze_outputs.py with the experiment Python first, then this script with
an environment containing reportlab and Pillow. No training is performed.
"""
from pathlib import Path
import json,math
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_LEFT
P=Path(__file__).resolve().parent
S=json.loads((P/'analysis_stats.json').read_text())
pdfmetrics.registerFont(TTFont('Body','/System/Library/Fonts/Supplemental/Arial.ttf'))
pdfmetrics.registerFont(TTFont('BodyBold','/System/Library/Fonts/Supplemental/Arial Bold.ttf'))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='BodyBold',italic='Body',boldItalic='BodyBold')
NAVY=colors.HexColor('#123047');TEAL=colors.HexColor('#117b82');GRAY=colors.HexColor('#52616c')
styles={
 'title':ParagraphStyle('title',fontName='BodyBold',fontSize=25,leading=29,textColor=NAVY,spaceAfter=12),
 'h':ParagraphStyle('h',fontName='BodyBold',fontSize=18,leading=22,textColor=NAVY,spaceAfter=12),
 'sub':ParagraphStyle('sub',fontName='BodyBold',fontSize=11,leading=15,textColor=TEAL,spaceBefore=9,spaceAfter=4),
 'body':ParagraphStyle('body',fontName='Body',fontSize=10.5,leading=14.2,spaceAfter=8),
 'small':ParagraphStyle('small',fontName='Body',fontSize=8.5,leading=11.2,textColor=GRAY,spaceAfter=7),
 'cell':ParagraphStyle('cell',fontName='Body',fontSize=9,leading=11.5),
 'headcell':ParagraphStyle('headcell',fontName='BodyBold',fontSize=9,leading=11.5,textColor=colors.white),
 'equation':ParagraphStyle('equation',fontName='Courier',fontSize=9.4,leading=14,spaceAfter=9,backColor=colors.HexColor('#eff5f6'),borderPadding=8)
}
story=[];W=528

def para(t,style='body'):story.append(Paragraph(t,styles[style]))
def heading(t):para(t,'h')
def sub(t):para(t,'sub')
def page(n,t):
    if n>1:story.append(PageBreak())
    para(f'PITFALLS OUTPUT REVIEW  /  {n:02d}','small');heading(t)
def table(rows,widths):
    data=[[Paragraph(escape(str(c)),styles['headcell' if i==0 else 'cell']) for c in row] for i,row in enumerate(rows)]
    t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY),('VALIGN',(0,0),(-1,-1),'TOP'),
                         ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),
                         ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#f0f5f7'),colors.white]),
                         ('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#bdcbd1'))]))
    story.append(t);story.append(Spacer(1,9))
def fig(name,height=190):
    story.append(Image(str(P/'figures'/name),width=W,height=height,kind='proportional'));story.append(Spacer(1,6))
def fmt(x):
    if x is None:return '-'
    x=float(x)
    if not math.isfinite(x):return str(x)
    if x==0:return '0'
    return f'{x:.3g}'
def c(name,r,e=1):return S['comparison'][name][str(r)][str(e)]
def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor('#d5dfe4'));canvas.line(42,37,570,37)
    canvas.setFont('Body',8);canvas.setFillColor(GRAY)
    canvas.drawString(42,25,'ESE 618  |  Analysis of saved outputs  |  November 5, 2026')
    canvas.drawRightString(570,25,str(doc.page))

# 1
page(1,'What the pitfalls experiments actually show')
para('A standalone analysis of the saved experiments','sub')
para('The experiments study whether a controller can recover from a departure that its demonstrations did not show, and whether history or action commitment can help. The strongest new result is conditional: with corrective training coverage, partial observation needs history two for accurate one-step control. Narrow data can remain inadequate even when the state is reconstructible.')
for title,text in [
 ('History and training coverage solve different problems.','History can make hidden state inferable. Recovery data teach how to act on it. Neither property alone guarantees a trained controller succeeds.'),
 ('The original hard condition is narrow training.','The expert stays on x1=0, so the learner sees no expert correction to x1. A small test departure exposes this missing behavior.'),
 ('Long history is not always better.','Narrow-data fits improve in the tested grid. With partial recovery training, history two is already sufficient and longer histories slightly increase tracking loss.'),
 ('Stability and tracking are separate.','A radius below one establishes eventual decay for the fitted linear loop. It does not establish accurate expert imitation. A small finite-rollout loss does not establish stability.')]:
    sub(title);para(text)
sub('Scope of this review')
para('Eight saved runs are reviewed: five active snapshots and three archived versions. They contain 2,565 learned seed/configuration records, including repeated horizon prefixes and reused training seeds. This is not 2,565 independent experiments. No new controllers were trained for this report.')
para('The audit reconciled 1,215 controller-level means with 50,040 saved individual rollout rows, checked 2,400 serialized partial-observation inputs, and recorded hashes for 93 source files. Details and machine-readable values accompany the PDF.','small')

# 2
page(2,'Design: where the hardness enters')
para('The fixed plant is the two-dimensional linear component of the challenging pair in Simchowitz, Pfrommer and Jadbabaie. At mu=1/8, the matched expert makes x1 vanish in one step and shrinks x2 by 0.75 each step. The plant itself is also stable. A learned feedback controller can nevertheless destabilize it. In the paper, two plants share identical narrow demonstrations but need different off-support corrections. Our sweep fixes plant A1; it does not test the full two-plant worst-case guarantee.')
para('Plant: x(next) = A x + u; expert: u = K x','equation')
table([['Choice','What the learner receives','What the condition tests'],
 ['Full observation','Current/past x1 and x2, plus applied actions','Feedback selection with directly visible state'],
 ['Partial observation','Only y=x2, plus applied actions','Whether history resolves hidden x1'],
 ['Narrow training','Expert trajectories confined to x1=0','Recovery behavior absent from training'],
 ['Recovery training','Known-action exploratory histories with expert continuation labels','Learning with wider, informative coverage']], [110,205,213])
para('In recovery training, applied actions are Kx plus Gaussian probes of standard deviation 0.05. These probes are known inputs, not unknown process disturbances. At each visited state, the expert/model supplies a nominal future chunk K F^j x, where F=A+K. Past input features retain the actions actually applied. Replacing them with expert target actions would invalidate reconstruction.')
sub('Testing is independent after initialization')
para('Current runs use 32 training trajectories of 80 steps per seed. Test cases are 20 pairs sharing x2 in [-1,1]: one state has x1=0 and the other has signed |x1| between 0.0005 and 0.0015. A common 15-step expert warm-up fills history; the x1 departure is injected at deployment. The learner then controls for 200 steps without expert queries or continuing noise. A separate expert rollout provides the scoring reference. The 1,000-step canonical diagnostic is a different, single initial-state test.')
para('Matching training target times across histories creates an additional scale shift: narrow targets start at step 15, where |x2| is at most 0.75^15 = 0.0134, but deployment |x2| can approach one. The resulting recovery test includes an amplitude distribution shift, rather than ordinary same-distribution generalization. Feature scaling and ridge sensitivity therefore deserve a separate check.','small')
para('The hidden departure is deliberately inconsistent with the immediately preceding noiseless history. Under partial observation it is invisible at the first decision. This is a recovery stress test, not a clean reconstruction experiment with an initially consistent state buffer.','small')

# 3
page(3,'Full observation + narrow training')
para('The current five-seed sweep uses histories 1, 2, 4, 8 and 16, prediction lengths 1, 2, 4, 8 and 16, and valid executed prefixes. This is the cleanest experiment isolating how ridge-selected history feedback changes on the original narrow-data difficulty.')
fig('history_execution.png',205)
rows=[['History','Mean MSE at ell=1','Worst rate','Shortest passing execution']]
for row in S['criteria']['current']:
    r=int(row['context']);v=S['current'][str(r)]['1']
    rows.append([r,fmt(v['mean']),f"{v['worst_rate']:.5f}",row['shortest_execution'] or 'None'])
table(rows,[65,160,100,203])
para('At history eight, executing one action remains unstable (rate 1.01892), whereas execution eight is stable (0.99544) and has mean test MSE 2.26e-6. At history sixteen, execution one is stable (0.97110) with mean MSE 6.49e-7. This supports a reduction in the need for commitment within this grid.')
para('A setting passes only if every seed is stable and its mean perturbed-test MSE is at most 1e-5. The threshold is illustrative, not a paper-prescribed target. None means no tested setting passes. History sixteen already observes the same full state as history one; its benefit is not extra sensing information.')
para('Source: pitfalls/results/context_chunking/{metrics.csv,context_summary.csv}. Curves use H=16 and arithmetic means across five seeds.','small')

# 4
page(4,'Sensing versus coverage: the four-way comparison')
para('Each sensing/training condition contains 135 learned records across three seeds, histories 1,2,4,8,16, prediction lengths 1,4,16 and valid execution prefixes. Each controller uses the same 40 held-out states. The comparison below fixes one-step execution and H=16.')
fig('coverage_sensing.png',205)
rows=[['Condition','History','Mean test MSE','Worst rate','Stable seeds']]
for name,r in [('full_narrow',2),('partial_narrow',2),('partial_narrow',16),('full_recovery',1),('partial_recovery',1),('partial_recovery',2),('partial_recovery',16)]:
    v=c(name,r);rows.append([name.replace('_',' / '),r,fmt(v['mean']),f"{v['worst_rate']:.5f}",f"{v['stable_seeds']}/{v['seeds']}"])
table(rows,[152,52,130,102,92])
para('Two results separate the mechanisms. First, full and partial narrow fits coincide across all paired settings: omitting an always-zero training feature does not change the effective ridge fit. Second, recovery training works with history one under full sensing but needs history two under partial sensing. Better coverage cannot compensate for insufficient current information in the tested history-one learner.')
para('The saved on-support controls sharpen this interpretation. Partial recovery at r=1 already has mean MSE 1.53e19 when x1 starts at zero, almost the same as its perturbed loss. It fails nominal tracking too, not only hidden-jump recovery. At r=2, support MSE is 6.82e-15 while perturbed MSE is 7.15e-9, isolating the remaining recovery transient.','small')
para('More data do not uniformly help: partial recovery at history one is worse than partial narrow and remains unstable. The added examples cannot be represented accurately from a single scalar observation. These statements concern this learner and protocol, not all partial-observation controllers.','small')

# 5
page(5,'How execution changes the result')
para('Execution length is the number of predicted actions committed before using new observations to replan. It differs from prediction length: H says how many actions are predicted, while ell says how many of them are actually used.')
rows=[['Executed prefix','Partial narrow, r=8\nMean MSE / rate','Partial recovery, r=2\nMean MSE / rate']]
for e in [1,2,4,8,16]:
    a,b=c('partial_narrow',8,e),c('partial_recovery',2,e)
    rows.append([e,f"{fmt(a['mean'])} / {a['worst_rate']:.5f}",f"{fmt(b['mean'])} / {b['worst_rate']:.5f}"])
table(rows,[105,211,212])
sub('Commitment helps a bad feedback extension')
para('For narrow training at r=8, longer execution reduces the measured loss and eventually stabilizes the fitted controller. It postpones repeated use of a feedback rule that is inaccurate on off-demonstration histories. Execution eight is the shortest tested setting passing the stated criterion.')
sub('Commitment delays correction once learning succeeds')
para('For partial recovery at r=2, all listed execution lengths are stable, but error rises from 7.15e-9 at ell=1 to 2.64e-7 at ell=16, about 37 times larger. The initial departure becomes observable after one transition; a committed controller cannot revise actions until the next boundary. Thus the delayed-feedback cost appears even without continuing noise.')
sub('Predicting farther ahead has no independent effect here')
para('Ridge regression fits output columns independently. With matched inputs, adding future-action targets leaves the earlier fitted action rows unchanged. All saved sweeps satisfy prefix agreement to numerical precision (maximum relative loss gap about 4.2e-9). Overlapping H curves are a property of this model, not evidence that chunk training never matters for shared-parameter neural learners.')
para('Across both narrow sensing conditions, shortest passing execution is None, None, None, 8, 1 as history grows. For full recovery, it is 1 at every history. For partial recovery it is None at history one, then 1 at every tested history of at least two.','small')

# 6
page(6,'What the partial-observation learner actually sees')
para('The partial sensor is y=x2. Its two-observation matrix has rows [0,1] and [-0.1875,0.75], with nonzero determinant. The noiseless plant is observable with history two. This is a statement about available information, not a guarantee that a learner uses it.')
fig('learner_early.png',205)
rows=[['Step','Hidden x1','Observed x2','Model estimate x1','Applied u1']]
g=S['learner_view']['learned r=2']['first_three']
for v in g:rows.append([v['step'],fmt(v['hidden_x1']),f"{float(v['observed_y']):.7f}",fmt(v['model_estimated_x1']),f"{float(v['actual_u1']):.7f}"])
table(rows,[45,110,115,140,118])
para('At the first decision, perturbed and unperturbed states have identical partial-observation features. The history-two learner therefore cannot immediately condition its action on the hidden jump. At the next step, the changed x2 and known preceding action reveal x1. The displayed known-model estimate is a diagnostic; learned policies are not given this reconstructed state.')
para('In the saved canonical recovery trace, |x1| first drops below 1e-6 at steps 2,4,8,16 for learned histories 2,4,8,16, respectively. The model observer reaches that level at step 2. Longer buffers retain more of the initialization mismatch; this is consistent with the slower correction visible in the traces. It is not a proof that every longer history must be slower.')
para('The complete learner_view.png also plots reconstruction and action errors. On unstable trajectories, absolute floating-point reconstruction error can grow with state magnitude even when the reconstruction identity remains valid mathematically. The 1e-16 trace floor is display-only.','small')

# 7
page(7,'Mean loss, seed variation and reference controllers')
para('For each trained controller, test MSE averages ||x_learner - x_expert|| squared over the 20 perturbed states and 200 scored steps. The arithmetic mean across training seeds estimates expected loss over training and test randomness. The expert Kx is deterministic; exploration and sampled states supply randomness. Coordinates receive equal weight, with no per-coordinate normalization.')
rows=[['Partial recovery, r=1, ell=1','Test MSE','Per-step rate']]
for v in S['seed_effect']['partial_recovery_r1']:rows.append([f"Training seed {v['seed']}",fmt(v['loss']),f"{v['rate']:.5f}"])
v=S['seed_effect']['summary'];rows+=[['Mean across seeds',fmt(v['mean']),'-'],['Median across seeds',fmt(v['median']),'-']]
table(rows,[253,150,125])
para('The largest seed contributes more than 99.99% of the total loss in this setting. The mean 1.54e19 and median 2.38e14 answer different questions. Reporting the mean exposes catastrophic fits; reporting only the median would obscure their expected-cost impact. Three seeds are inadequate for a precise tail-risk or confidence claim.')
rows=[['Reference on the current test set','Mean MSE','Information used']]
for v in S['baselines']['partial_recovery']:
    if v['controller'] in ['expert K1','analytic memory (model-informed)','zero control (stable plant reference)','known-model observer (partial)']:
        label=v['controller'];info='Full-state expert' if label=='expert K1' else 'Full-state + known model' if label.startswith('analytic') else 'No observations' if label.startswith('zero') else 'Partial histories + known model'
        rows.append([label,fmt(v['test_loss']),info])
table(rows,[245,100,183])
para('The partial recovery learner at r=2 has mean MSE 7.15418e-9, nearly matching the partial model observer at 7.15412e-9. This demonstrates successful learning of useful history-based behavior under informative coverage. It does not establish the observer as the optimal possible tracking policy. Full-state references have privileged information under partial sensing.')
para('Averages can also hide difficult test states: for partial recovery r=2, the worst saved perturbed-rollout MSE is 1.44e-8, about twice the mean. The pass rule constrains each seed mean; it does not require every individual test rollout to satisfy the threshold.','small')
para('Original charts generally show medians across seeds; this report recomputes means from raw rows. Finite-horizon loss depends on time, units and perturbation scale. Without continuing noise, stable transient errors can average toward zero as the horizon grows, even for imperfect tracking.','small')

# 8
page(8,'Stability, long runs and the theory connection')
para('The exact boundary map includes the plant state and history buffers, with actions frozen within each chunk. Spectral radius below one establishes asymptotic stability for this linear controller. Compare radius^(1/ell) across execution lengths; the raw boundary radius covers different durations.')
rows=[['History / execution','200-step test-set mean','1000-step canonical mean','Worst rate']]
for v in S['long_examples']:rows.append([f"r={v['r']}, ell={v['e']}",fmt(v['test_mean']),fmt(v['long_canonical_mean']),f"{v['worst_rate']:.5f}"])
table(rows,[130,139,145,114])
para('The columns use different initial-state collections and horizons; they are not a paired estimate of horizon effects. Nonetheless the unstable r=8,ell=1 controller has an enormous long-run canonical error despite modest 200-step test loss. Even r=4,ell=16 remains unstable at rate 1.00548, so its small short-run error cannot justify deployment.')
sub('What Kyle\'s theory supports')
para('Reconstruction explains why history two can contain enough information under partial observation. His chunk-stability proposition explains suppression of feedback sensitivity through commitment, subject to decaying incremental plant responses and chunk sensitivities. It does not itself prove that more history shortens execution: its constants become more conservative with context, and it assumes ell at least r-1.')
sub('What is separately derived for this ridge example')
para('Narrow histories are rank one. Their closed-form ridge fit distributes feedback over past observations and actions. A small-gain certificate for one-step control is 48 alpha_r + beta_r &lt; 1, where alpha_r and beta_r are absolute coefficient sums. In the zero-penalty limit its value is 1.8536 at r=8 and 0.2021 at r=16, certifying the latter. This is learner- and plant-specific; it is a stability certificate, not a monotone MSE theorem.')
para('Neither reconstruction nor the chunk theorem identifies an expert from uncovered training directions. A broader learner theorem still needs deployment-error or gain guarantees. The experiments do not verify every policy-class assumption in Kyle\'s chunk bound and should not be presented as a direct numerical validation of that bound.')

# 9
page(9,'Archived runs: what changes, and what survives')
para('Archived results are retained evidence, not discarded failures. Their protocols differ from the active recovery tests; they cannot be pooled into one performance estimate.')
rows=[['Saved run','Protocol','Learned rows','Main finding']]
for row in [
 ['aligned','200 steps; continuing noise SD .01; H=16; r<=8',900,'Full persistent excitation succeeds; partial persistent excitation fails.'],
 ['chunk_execution','200 steps; continuing noise; fixed r=2; varied H and ell',450,'H prefixes overlap; execution changes feedback.'],
 ['hard_chunk_execution','60-step noiseless recovery; r<=8',300,'Longer history/commitment lowers loss, but finite loss does not replace stability.']]:rows.append(row)
table(rows,[119,167,60,182])
rows=[['Noisy aligned condition (ell=1)','r','Mean tracking MSE','Worst rate']]
for obs,reg,r in [('full','initial',1),('full','initial',2),('full','persistent',2),('partial','persistent',2),('full','narrow',8)]:
    v=next(x for x in S['historical']['archive_aligned'] if x['observation']==obs and x['training']==reg and x['context']==r)
    rows.append([f'{obs} / {reg}',r,fmt(v['mean_mse']),f"{v['worst_rate']:.5f}"])
table(rows,[230,45,140,113])
para('The initial-excitation regime illustrates a counterexample to universal history improvement: full observation succeeds at r=1 and fails at r=2. The expert immediately removes x1, so later expert histories again have little coverage of recovery. Persistent process disturbances preserve coverage under full sensing but make current hidden state partly unpredictable under partial sensing.')
para('Current recovery data instead use known exploratory actions and noiseless state transitions, plus nominal expert continuation labels. Therefore the successful partial-recovery result is not a replication or refutation of the older noisy partial failure. Older chunk targets also include future noisy expert responses, unlike the current counterfactual labels. The earlier no-feasible-narrow result covered r<=8, a different tolerance (RMS .05), and continuing noise.','small')
para('The archived hard-example figure independently shows an initial x1=0.001 growing to 1.17 under minimum-norm feedback and 1.80e16 under the wrong expert after 60 steps; the correct expert removes it. Those static-controller curves illustrate the construction, not learned-policy performance.','small')

# 10
page(10,'How to use the outputs, and what to test next')
table([['Output','Question it answers'],
 ['metrics.csv','How does each trained controller perform, and is its fitted loop stable?'],
 ['test_rollouts.csv / test_states.csv','Which individual test cases produce the aggregate loss?'],
 ['context_summary.csv / execution_candidates.csv','Which tested execution lengths pass every-seed loss and stability checks?'],
 ['sample_trajectories.csv / sample_rollouts.png','How does one fixed deployment evolve? These are not test-set averages.'],
 ['learner_inputs.csv / learner_view.csv','What observations and actions enter the partial policy, and what does it do?'],
 ['baselines.csv','How do expert, zero, analytic-memory and observer references compare?'],
 ['config.json / source_manifest.json','Which protocol and exact saved files underpin the conclusions?']], [235,293])
sub('Main limitations')
para('The fixed plant is open-loop stable; the test departures are small and drawn from a narrow chosen range. Initialization relies on expert warm-up. Current tests have no continuing process or measurement noise. Recovery training assumes state-aware expert labels and a simulator to form future expert targets. Three or five reused seeds do not justify statistical confidence or a generalization theorem. Thresholds and investigated history grids were explored on these data; confirmation needs fresh data.')
sub('Next experiments, in order')
para('1. Freeze a meaningful loss/stability criterion, then repeat with fresh training and test seeds. Report seed means, ranges and instability counts.<br/>2. Sweep perturbation magnitude and test horizon. Compare cumulative and late-window errors as well as full-episode MSE, so transient dilution cannot drive the conclusion.<br/>3. Add measurement and process noise separately. Compare raw-history learning against an observer with a stated noise model.<br/>4. Check feature normalization and ridge penalties. Then vary plant stability and observability before extending to more general learners.')
sub('Source and reproduction notes')
para('Active data: pitfalls/results/context_chunking and pitfalls/results/partial_observation/{full_narrow,partial_narrow,full_recovery,partial_recovery}. Historical data: archive/pitfalls-before-focus/results/{aligned,chunk_execution,hard_chunk_execution}. Scalar-controller and optimization scripts in that archive have no additional retained result folders in this review; they are not extra empirical evidence. The separate cyclic observability study is outside this report\'s scope.','small')
para('Literature: <link href="https://arxiv.org/abs/2503.09722v4" color="#117b82">Simchowitz et al., Pitfalls (2025)</link>; <link href="https://arxiv.org/abs/1703.09327v2" color="#117b82">Laskey et al., DART (2017)</link>; <link href="https://arxiv.org/abs/1011.0686v3" color="#117b82">Ross et al., DAgger (2011)</link>; <link href="https://arxiv.org/abs/2507.09061v5" color="#117b82">Zhang et al., action chunking and exploration (2025)</link>. These motivate mechanisms, not the exact sizes or protocols used here.','small')

doc=SimpleDocTemplate(str(P/'pitfalls-analysis.pdf'),pagesize=(612,792),leftMargin=42,rightMargin=42,topMargin=43,bottomMargin=46,
                      title='Pitfalls Experiments: Outputs, Findings, and Limits',author='ESE 618 analysis')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(P/'pitfalls-analysis.pdf')
