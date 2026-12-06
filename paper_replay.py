"""Part C. Exact replay of the starter CSVs; no simulated games."""
import csv
from itertools import groupby
from io_utils import ROOT, write_csv
from rl import (ACTIONS, ACTION_NAMES, END, Transition, Model, MonteCarlo, TD,
                QLearning, baseline)

# Independent reference values transcribed from the notebook, not learner outputs.
# Order: old, reward, successor (or max), target, new.
PAPER_TD = [
    [(0,0,0,0,0),(0,1,0,1,.1),(0,-1,0,-1,-.1),
     (0,0,0,0,0),(0,0,0,0,0),(0,0,0,0,0),(-.1,0,.1,.1,-.08),(.1,-1,0,-1,-.01)],
    [(-.08,0,-.01,-.01,-.073),(-.01,1,0,1,.091),(-.073,-1,0,-1,-.1657),
     (0,0,0,0,0),(0,0,0,0,0),(0,0,0,0,0),(-.1657,0,.091,.091,-.14003),(.091,-1,-1,-1,-.0181)]
]
PAPER_Q = [
    PAPER_TD[0].copy(),
    [(-.08,0,0,0,-.072),(-.01,1,0,1,.091),(-.072,-1,0,-1,-.1648),
     (0,0,0,0,0),(0,0,0,0,0),(0,0,0,0,0),(-.1648,0,.091,.091,-.13922),(.091,-1,0,-1,-.0181)]
]
PAPER_MODEL = {('A',1,'B'):(2,3,2/3,0),('A',1,END):(1,3,1/3,-1),
               ('B',0,END):(2,2,1,0),('C',1,'D'):(1,1,1,0),
               ('D',1,'E'):(1,1,1,0),('E',0,END):(1,1,1,0)}
PAPER_RETURNS = [1,1,-1,0,0,0,-1,-1]
PAPER_TD_FINAL = [{'A':-.08,'B':-.01},{'A':-.14003,'B':-.0181}]
PAPER_Q_FINAL = [{('A',1):-.08,('B',0):-.01},{('A',1):-.13922,('B',0):-.0181}]


def load_input():
    with (ROOT/'data/states.csv').open(newline='') as f:
        observations = {r['label']: (int(r['player_sum']), int(r['dealer_showing']), bool(int(r['usable_ace'])))
                        for r in csv.DictReader(f)}
    with (ROOT/'data/paper-games.csv').open(newline='') as f:
        rows = [Transition(int(r['game']), int(r['step']), r['state'], int(r['action']),
                           r['next_state'], float(r['reward']), r['terminated'].lower() == 'true')
                for r in csv.DictReader(f)]
    assert len(rows) == 8 and list(observations) == list('ABCDE')
    assert all(t.action == baseline(observations[t.state]) for t in rows)
    return observations, rows


def run():
    out = ROOT/'outputs/paper-replay'
    obs, rows = load_input()
    states = list(obs)
    policy = lambda s: baseline(obs[s])
    comparisons = []

    def compare(method, state, step, paper, actual, note=''):
        difference = actual - paper
        if abs(difference) <= 1e-12:
            note = note or 'Matches (within floating-point precision)'
        comparisons.append([method,state,step,paper,actual,difference,note])

    model = Model()
    for t in rows:
        model.update(t)
    model_rows = list(model.rows())
    write_csv(out/'model.csv',['state','action','next_state','count','pair_count','T','R'],
              [(s,ACTION_NAMES[a],ns,n,total,p,r) for s,a,ns,n,total,p,r in model_rows])
    write_csv(out/'unobserved_pairs.csv',['state','action','status'],
              [(s,ACTION_NAMES[a],'unobserved') for s in states for a in ACTIONS if (s,a) not in model.pair_counts])
    for s,a,ns,n,total,p,r in model_rows:
        for field, paper, actual in zip(('count','pair_count','T','R'),PAPER_MODEL[s,a,ns],(n,total,p,r)):
            compare('Model-based',f'{s}/{ACTION_NAMES[a]}/{ns}',field,paper,actual)
    _, _, history = model.evaluate(states,policy,sweeps=2,exact=True)
    write_csv(out/'model_values.csv',['state','V0','V1','V2'],[(s,*(h[s] for h in history)) for s in states])
    for i,h in enumerate(history):
        for s in states:
            compare('Model-based',s,f'sweep {i}',-1/3 if s=='A' and i else 0,h[s])

    mc = MonteCarlo()
    mc_rows = []
    for _, episode in groupby(rows,key=lambda t:t.game):
        for t,g in mc.update_episode(list(episode)):
            mc_rows.append([t.game,t.step,t.state,g])
    write_csv(out/'mc_returns.csv',['game','step','state','return'],mc_rows)
    for (game,step,s,g),paper in zip(mc_rows,PAPER_RETURNS):
        compare('Monte Carlo',s,f'game {game}.{step} return',paper,g)
    mc_v = mc.values()
    write_csv(out/'mc_values.csv',['state','count','V'],[(s,mc.counts[s],mc_v[s]) for s in states])
    for s,n in zip(states,[3,2,1,1,1]):
        compare('Monte Carlo',s,'count',n,mc.counts[s])
        compare('Monte Carlo',s,'final value',-1/3 if s=='A' else 0,mc_v[s])

    td = TD()
    q = QLearning()
    td_rows, q_rows, td_final, q_final = [],[],[],[]
    for pass_no in (1,2):
        for i,t in enumerate(rows):
            actual_td = td.update(t)
            actual_q = q.update(t)
            for method,actual,reference,log in [('TD(0)',actual_td,PAPER_TD,td_rows),('Q-learning',actual_q,PAPER_Q,q_rows)]:
                log.append([pass_no,t.game,t.step,t.state,ACTION_NAMES[t.action],t.next_state,*actual])
                for field,paper,value in zip(('old','reward','successor','target','new'),reference[pass_no-1][i],actual):
                    note = ''
                    if method=='TD(0)' and pass_no==2 and i==7 and field=='successor':
                        note='Original Part B p.5 writes -1 for V(END); correct continuation is 0. Target and new V are already correct.'
                    compare(method,f'{t.state}/{ACTION_NAMES[t.action]}',f'pass {pass_no}, {t.game}.{t.step}, {field}',paper,value,note)
        td_final.append(td.v.copy()); q_final.append(q.q.copy())
        for s in states:
            compare('TD(0)',s,f'pass {pass_no} final',PAPER_TD_FINAL[pass_no-1].get(s,0),td.v.get(s,0))
            for a in ACTIONS:
                compare('Q-learning',f'{s}/{ACTION_NAMES[a]}',f'pass {pass_no} final',PAPER_Q_FINAL[pass_no-1].get((s,a),0),q.value(s,a))
    common=['pass','game','step','state','action','next_state','old','reward','successor','target','new']
    write_csv(out/'td_updates.csv',common,td_rows)
    write_csv(out/'q_updates.csv',common[:8]+['max_next_q','target','new'],q_rows)
    write_csv(out/'td_values.csv',['state','pass_1','pass_2'],[(s,td_final[0].get(s,0),td_final[1].get(s,0)) for s in states])
    write_csv(out/'q_values.csv',['state','pass_1_hit','pass_1_stick','pass_2_hit','pass_2_stick','greedy'],
              [(s,q_final[0].get((s,1),0),q_final[0].get((s,0),0),q.value(s,1),q.value(s,0),'/'.join(ACTION_NAMES[a] for a in q.greedy_actions(s))) for s in states])
    write_csv(out/'final_comparison.csv',['state','model_based','MC','TD','Q_hit','Q_stick'],
              [(s,history[-1][s],mc_v[s],td.v.get(s,0),q.value(s,1),q.value(s,0)) for s in states])
    write_csv(out/'paper_vs_program.csv',['method','state_action','sweep_pass_update','paper_result','program_result','difference','explanation'],comparisons)
    print('PART C — outputs/paper-replay')
    for p in sorted(out.glob('*.csv')):
        print('\n'+p.name+'\n'+p.read_text())
    mismatches = [r for r in comparisons if abs(r[5])>1e-12]
    print(f'Compared {len(comparisons)} values; discrepancies: {len(mismatches)}')
    for r in mismatches:
        print(r)
    return comparisons

if __name__=='__main__':
    run()
