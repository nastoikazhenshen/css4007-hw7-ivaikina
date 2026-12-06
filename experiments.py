"""Part D: shared fixed-policy histories, Q training, and frozen evaluation."""
import argparse
import csv
import random
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from io_utils import ROOT, write_csv, write_json
from rl import (END, ACTIONS, ACTION_NAMES, GAMMA, ALPHA, Transition,
                Model, MonteCarlo, TD, QLearning, baseline)

SEEDS = (11, 22, 33)
CHECKPOINTS = (100, 1000, 10000)
EPSILONS = (0.2, 0.0)
LIMIT = 100
OUT = ROOT / 'outputs' / 'simulation'
LOG_HEADER = ['seed','game','step','player_sum','dealer_showing','usable_ace',
              'action','reward','next_observation','terminal','cut_off','raw_next_observation']
# Includes ALL valid observation encodings in this range, not just 12–21.
# Below 4 is impossible for a nonterminal hand in this game.
STATES = [(p,d,ace) for p in range(4,22) for d in range(1,11) for ace in (False,True)]


def environment():
    import gymnasium as gym
    return gym.make('Blackjack-v1', natural=False, sab=False)


def obs(x):
    return int(x[0]),int(x[1]),bool(x[2])


def encode(s):
    if s == END:
        return END
    return f'{s[0]},{s[1]},{int(s[2])}'


def decode(s):
    if s == END:
        return END
    p,d,a = map(int,s.split(','))
    return p,d,bool(a)


def play(env, game, policy, seed=None, on_transition=None):
    current = obs(env.reset(seed=seed)[0]) if seed is not None else obs(env.reset()[0])
    episode = []
    cutoff = False
    for step in range(1,LIMIT+1):
        action = policy(current)
        nxt,reward,terminated,truncated,_ = env.step(action)
        terminal = bool(terminated)
        cutoff = not terminal and (bool(truncated) or step == LIMIT)
        t = Transition(game,step,current,action,END if terminal else obs(nxt),float(reward),terminal,obs(nxt))
        episode.append(t)
        if on_transition is not None:
            on_transition(t)
        if terminal or cutoff:
            break
        current = t.next_state
    return episode,cutoff


def log_episode(writer,seed,episode,cutoff):
    for t in episode:
        writer.writerow([seed,t.game,t.step,*t.state,ACTION_NAMES[t.action],t.reward,
                         encode(t.next_state),t.terminated,cutoff and t is episode[-1],encode(t.raw_next_state) if t.raw_next_state is not None else encode(t.next_state)])


def collect_fixed(seed,path,n):
    path.parent.mkdir(parents=True,exist_ok=True)
    env = environment()
    stats = Counter()
    with path.open('w',newline='') as f:
        writer = csv.writer(f); writer.writerow(LOG_HEADER)
        try:
            for game in range(1,n+1):
                ep,cut = play(env,game,baseline,seed if game==1 else None)
                log_episode(writer,seed,ep,cut)
                stats['cut_offs' if cut else 'complete'] += 1
                if cut: print(f'UNEXPECTED CUT-OFF: fixed seed={seed} game={game}, steps={len(ep)}')
        finally:
            env.close()
    return stats


def read_episodes(path):
    from itertools import groupby
    with path.open(newline='') as f:
        for game, group in groupby(csv.DictReader(f),key=lambda r:int(r['game'])):
            ep=[];cut=False
            for r in group:
                t=Transition(game,int(r['step']),(int(r['player_sum']),int(r['dealer_showing']),r['usable_ace']=='True'),
                             0 if r['action']=='stick' else 1,decode(r['next_observation']),float(r['reward']),r['terminal']=='True',decode(r['raw_next_observation']))
                ep.append(t);cut |= r['cut_off']=='True'
            yield game,ep,cut


def matrix(path, states, getter):
    sums=sorted({s[0] for s in states})
    ace=states[0][2]
    write_csv(path,['player_sum',*range(1,11)],[(p,*(getter((p,d,ace)) for d in range(1,11))) for p in sums])


def checkpoint(folder,model,mc,td,visits,states,complete,excluded):
    folder.mkdir(parents=True,exist_ok=True)
    vals,info,_=model.evaluate(states,baseline,tolerance=1e-6,sweeps=10000)
    missing=info.pop('missing'); affected=info.pop('affected')
    mcv=mc.values()
    def status(s):
        if s in missing: return 'unobserved'
        if s in affected: return 'missing successor information'
        return 'estimated' if info['converged'] else 'not converged'
    def mv(s):
        return vals.get(s,'NA')
    write_json(folder/'model_status.json',{**info,'complete_games':complete,'excluded_cut_off_games':excluded,
               'estimated_state_count':len(vals),'unobserved_state_count':len(missing),'affected_state_count':len(affected),
               'missing_states':[encode(s) for s in sorted(missing)],
               'affected_states':[encode(s) for s in sorted(affected)]})
    write_csv(folder/'learned_model.csv',['state','action','next_state','count','pair_count','T','R'],
              [(encode(s),ACTION_NAMES[a],encode(ns),n,total,p,r) for s,a,ns,n,total,p,r in model.rows()])
    write_csv(folder/'pair_coverage.csv',['player_sum','dealer_showing','usable_ace','action','count','status'],
              [(*s,ACTION_NAMES[a],model.pair_counts[s,a], 'observed' if model.pair_counts[s,a] else 'unobserved') for s in states for a in ACTIONS])
    for ace in (False,True):
        subset=[s for s in states if s[2]==ace]; prefix='usable_ace' if ace else 'no_usable_ace'
        write_csv(folder/f'{prefix}_values.csv',['player_sum','dealer_showing','usable_ace','visits','model_value','model_status','mc_value','td_value'],
                  [(*s,visits[s],mv(s),status(s),mcv.get(s,'NA'),td.v.get(s,'NA') if td.counts[s] else 'NA') for s in subset])
        for name,getter in [('model',mv),('mc',lambda s:mcv.get(s,'NA')),('td',lambda s:td.v.get(s,'NA') if td.counts[s] else 'NA'),('visits',lambda s:visits[s]),('model_status',status)]:
            matrix(folder/f'{prefix}_{name}_matrix.csv',subset,getter)
    print(f'Fixed checkpoint {folder}: complete={complete}, excluded={excluded}, model sweeps={info["sweeps"]}, converged={info["converged"]}, missing={len(missing)}, affected={len(affected)}')
    return vals,mcv,td.v.copy(),visits.copy(),info


def fixed_run(seed,n,checkpoints):
    folder=OUT/'fixed'/f'seed-{seed}'
    log=folder/'games.csv'
    stats=collect_fixed(seed,log,n)
    model=Model();mc=MonteCarlo();td=TD();visits=Counter();complete=excluded=0
    reports=[]
    for game,ep,cut in read_episodes(log):
        # Keep all raw logs, but exclude incomplete episodes consistently from prediction.
        if cut:
            excluded+=1
        else:
            complete+=1
            for t in ep:
                model.update(t);td.update(t);visits[t.state]+=1
            mc.update_episode(ep)
        if game in checkpoints:
            states=sorted(set(STATES)|set(visits))
            v,m,t,c,info=checkpoint(folder/f'games-{game}',model,mc,td,visits,states,complete,excluded)
            for s in states:
                reports.append([seed,game,*s,c[s],v.get(s,'NA'),m.get(s,'NA'),t.get(s,'NA') if c[s] else 'NA'])
    assert complete==stats['complete'] and excluded==stats['cut_offs']
    return reports


def outcome(stats,ep,cut):
    if cut:
        stats['cut_offs']+=1
    else:
        r=ep[-1].reward
        stats[{1.0:'wins',-1.0:'losses',0.0:'draws'}[r]]+=1
        stats['reward_sum']+=r


def mean(stats):
    n=stats['wins']+stats['losses']+stats['draws']
    return stats['reward_sum']/n if n else None


def save_q(folder,q):
    states=sorted(set(STATES)|{s for s,a in q.q})
    for ace in (False,True):
        subset=[s for s in states if s[2]==ace];prefix='usable_ace' if ace else 'no_usable_ace'
        def greedy(s): return '/'.join(ACTION_NAMES[a] for a in q.greedy_actions(s))
        write_csv(folder/f'{prefix}_q_values.csv',['player_sum','dealer_showing','usable_ace','Q_stick','Q_hit','stick_visits','hit_visits','greedy','coverage'],
                  [(*s,q.value(s,0),q.value(s,1),q.counts[s,0],q.counts[s,1],greedy(s),'both' if all(q.counts[s,a] for a in ACTIONS) else 'partial' if any(q.counts[s,a] for a in ACTIONS) else 'unvisited') for s in subset])
        for name,getter in [('stick_q',lambda s:q.value(s,0)),('hit_q',lambda s:q.value(s,1)),('stick_visits',lambda s:q.counts[s,0]),('hit_visits',lambda s:q.counts[s,1]),('policy',greedy)]:
            matrix(folder/f'{prefix}_{name}_matrix.csv',subset,getter)


def train(seed,epsilon,n,block):
    folder=OUT/'q-learning'/f'epsilon-{epsilon:g}'/f'seed-{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    env=environment();rng=random.Random(seed);q=QLearning();total=Counter();chunk=Counter();curve=[]
    with (folder/'training_games.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(LOG_HEADER)
        try:
            for game in range(1,n+1):
                ep,cut=play(env,game,lambda s:q.action(s,rng,epsilon),seed if game==1 else None,q.update)
                # Online Q updates are legitimate even in a subsequently cut-off episode:
                # the last observed transition is not treated as terminal unless Gymnasium says so.
                log_episode(writer,seed,ep,cut)
                outcome(total,ep,cut);outcome(chunk,ep,cut)
                if cut: print(f'UNEXPECTED CUT-OFF: training seed={seed} epsilon={epsilon} game={game}, steps={len(ep)}')
                if game%block==0 or game==n:
                    curve.append([game,chunk['wins'],chunk['losses'],chunk['draws'],chunk['cut_offs'],mean(chunk)])
                    chunk=Counter()
        finally: env.close()
    write_csv(folder/'training_curve.csv',['games','wins','losses','draws','cut_offs','mean_reward'],curve)
    write_json(folder/'training_summary.json',{'seed':seed,'epsilon':epsilon,'games':n,**{k:total[k] for k in ('wins','losses','draws','cut_offs')},'mean_reward':mean(total)})
    save_q(folder,q)
    print(f'Training seed={seed}, epsilon={epsilon}: mean={mean(total)}, cut-offs={total["cut_offs"]}')
    return q,curve


def evaluate(seed,policy_name,q,n):
    eval_seed=1000+seed
    folder=OUT/'evaluation'/f'seed-{eval_seed}'/policy_name
    folder.mkdir(parents=True,exist_ok=True)
    rng=random.Random(eval_seed);env=environment();stats=Counter()
    policy=baseline if q is None else lambda s:q.action(s,rng,0.0)
    snapshot=None if q is None else (dict(q.q),dict(q.counts))
    with (folder/'games.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(LOG_HEADER)
        try:
            for game in range(1,n+1):
                ep,cut=play(env,game,policy,eval_seed if game==1 else None)
                log_episode(writer,eval_seed,ep,cut);outcome(stats,ep,cut)
                if cut: print(f'UNEXPECTED CUT-OFF: evaluation seed={eval_seed} policy={policy_name} game={game}, steps={len(ep)}')
        finally: env.close()
    if q is not None: assert snapshot==(dict(q.q),dict(q.counts)),'Evaluation changed trained table'
    row=[seed,policy_name,eval_seed,stats['wins'],stats['losses'],stats['draws'],stats['cut_offs'],mean(stats)]
    write_json(folder/'summary.json',dict(zip(['training_seed','policy','evaluation_seed','wins','losses','draws','cut_offs','mean_reward'],row)))
    print('Evaluation:',row)
    return row


def plot(curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for eps in EPSILONS:
        fig,ax=plt.subplots(figsize=(9,5))
        for seed in SEEDS:
            data=curves[seed,eps]
            ax.plot([r[0] for r in data],[r[-1] for r in data],label=f'Seed {seed}')
        ax.set(xlabel='Training games',ylabel='Mean reward per block',title=f'Q-learning training — epsilon={eps:g}')
        ax.legend();ax.grid(alpha=.25);fig.tight_layout()
        (OUT/'plots').mkdir(parents=True,exist_ok=True)
        fig.savefig(OUT/'plots'/f'training-epsilon-{eps:g}.png',dpi=150);plt.close(fig)


def run(quick=False):
    global OUT
    OUT=ROOT/'outputs'/('smoke-test' if quick else 'simulation')
    fixed_n,train_n,eval_n,block=(100,200,100,50) if quick else (10000,50000,10000,1000)
    checkpoints=(100,) if quick else CHECKPOINTS
    import sys
    write_json(OUT/'configuration.json',{'python':sys.version,'gymnasium':version('gymnasium'),'numpy':version('numpy'),'matplotlib':version('matplotlib'),'environment':'Blackjack-v1','natural':False,'sab':False,'gamma':GAMMA,'alpha':ALPHA,'seeds':SEEDS,'epsilons':EPSILONS,'fixed_games':fixed_n,'training_games':train_n,'evaluation_games':eval_n,'checkpoints':checkpoints,'training_block':block,'player_action_limit':LIMIT,'quick':quick,'cutoff_handling':'Fixed-policy prediction excludes entire incomplete games; online Q retains observed updates with nonterminal continuation; outcome statistics exclude cut-offs.'})
    reports=[];curves={};evaluation=[]
    for seed in SEEDS:
        reports.extend(fixed_run(seed,fixed_n,checkpoints))
        evaluation.append(evaluate(seed,'baseline',None,eval_n))
        for eps in EPSILONS:
            q,curve=train(seed,eps,train_n,block);curves[seed,eps]=curve
            evaluation.append(evaluate(seed,f'epsilon-{eps:g}',q,eval_n))
    write_csv(OUT/'fixed_policy_comparison.csv',['seed','games','player_sum','dealer_showing','usable_ace','visits','model_based','MC','TD'],reports)
    # Convenient evidence for student's own comparison: most/least visited observed states per checkpoint.
    from itertools import groupby
    examples=[]
    for _,group in groupby(reports,key=lambda r:(r[0],r[1])):
        observed=[r for r in group if r[5]>0];observed.sort(key=lambda r:r[5])
        examples.extend([['rare',*r] for r in observed[:3]]+[['frequent',*r] for r in observed[-3:]])
    write_csv(OUT/'fixed_policy_examples.csv',['frequency','seed','games','player_sum','dealer_showing','usable_ace','visits','model_based','MC','TD'],examples)
    tracked=[]
    for seed in SEEDS:
        final=[r for r in reports if r[0]==seed and r[1]==fixed_n and r[5]>0]
        final.sort(key=lambda r:r[5])
        selected={tuple(r[2:5]): 'rare' for r in final[:3]}
        selected.update({tuple(r[2:5]): 'frequent' for r in final[-3:]})
        tracked.extend([[selected[tuple(r[2:5])],*r] for r in reports if r[0]==seed and tuple(r[2:5]) in selected])
    write_csv(OUT/'fixed_policy_tracked_states.csv',['frequency_at_final_checkpoint','seed','games','player_sum','dealer_showing','usable_ace','visits','model_based','MC','TD'],tracked)
    write_csv(OUT/'evaluation_summary.csv',['training_seed','policy','evaluation_seed','wins','losses','draws','cut_offs','mean_reward'],evaluation)
    plot(curves)
    print(f'Finished. Results: {OUT}')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--quick',action='store_true',help='Small smoke test; not submission results')
    run(parser.parse_args().quick)
