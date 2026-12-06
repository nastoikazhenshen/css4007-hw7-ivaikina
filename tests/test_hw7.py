import unittest
from unittest.mock import patch
from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path
import random

from rl import Model, MonteCarlo, TD, QLearning, Transition, END
from paper_replay import load_input
import experiments as ex

class TestLearners(unittest.TestCase):
    def test_replay(self):
        obs,rows=load_input();m=Model();td=TD();q=QLearning();mc=MonteCarlo()
        from itertools import groupby
        for _,g in groupby(rows,key=lambda t:t.game):
            ep=list(g);mc.update_episode(ep)
            for t in ep:m.update(t)
        values,_,history=m.evaluate(obs,lambda s:ex.baseline(obs[s]),sweeps=2,exact=True)
        self.assertAlmostEqual(values['A'],-1/3)
        self.assertEqual(len(history),3)
        self.assertAlmostEqual(mc.values()['A'],-1/3)
        for _ in range(2):
            for t in rows:td.update(t);q.update(t)
        self.assertAlmostEqual(td.v['A'],-.14003)
        self.assertAlmostEqual(td.v['B'],-.0181)
        self.assertAlmostEqual(q.value('A',1),-.13922)
        self.assertAlmostEqual(q.value('B',0),-.0181)
        self.assertEqual(q.greedy_actions('B'),[1])
    def test_model_missing(self):
        m=Model();m.update(Transition(1,1,'A',1,'B',0,False))
        v,i,_=m.evaluate(['A','B'],lambda s:1)
        self.assertEqual(v,{})
        self.assertEqual(i['missing'],{'B'});self.assertEqual(i['affected'],{'A'})
    def test_every_visit(self):
        mc=MonteCarlo();mc.update_episode([Transition(1,1,'A',1,'A',0,False),Transition(1,2,'A',0,END,1,True)])
        self.assertEqual(mc.counts['A'],2);self.assertEqual(mc.values()['A'],1)
        with self.assertRaises(ValueError):mc.update_episode([Transition(1,1,'A',1,'A',0,False)])
    def test_terminal(self):
        td=TD();td.v[END]=99;q=QLearning();q.q[END,0]=99
        t=Transition(1,1,'A',1,END,-1,True)
        self.assertEqual(td.update(t)[2],0);self.assertEqual(q.update(t)[2],0)
    def test_greedy_frozen(self):
        q=QLearning();rng=random.Random(11)
        self.assertEqual({q.action('A',rng) for _ in range(100)},{0,1})
        self.assertEqual(dict(q.q),{});self.assertEqual(dict(q.counts),{})

class FakeEnv:
    """Test double: verifies logging, seed handling and terminal conversion, not real Blackjack."""
    def __init__(self, endless=False):self.seeds=[];self.endless=endless
    def reset(self,seed=None):self.seeds.append(seed);return (18,6,False),{}
    def step(self,a):
        if self.endless:return (18,6,False),0,False,False,{}
        return ((20,6,False),0,False,False,{}) if a else ((20,6,False),1,True,False,{})
    def close(self):pass

class TestPipeline(unittest.TestCase):
    def test_play(self):
        env=FakeEnv();ep,cut=ex.play(env,1,ex.baseline,11)
        self.assertEqual([t.action for t in ep],[1,0]);self.assertEqual(ep[-1].next_state,END);self.assertFalse(cut)
        ex.play(env,2,ex.baseline);self.assertEqual(env.seeds,[11,None])
    def test_cutoff(self):
        ep,cut=ex.play(FakeEnv(True),1,ex.baseline,11)
        self.assertTrue(cut);self.assertEqual(len(ep),100);self.assertFalse(ep[-1].terminated)
    def test_small_pipeline(self):
        with TemporaryDirectory() as tmp, patch.object(ex,'OUT',Path(tmp)),patch.object(ex,'environment',FakeEnv):
            rows=ex.fixed_run(11,5,(2,5));self.assertTrue(rows)
            q,curve=ex.train(11,.2,5,2);self.assertEqual(len(curve),3)
            result=ex.evaluate(11,'epsilon-0.2',q,5)
            self.assertEqual(sum(result[3:7]),5)
            self.assertTrue((Path(tmp)/'fixed/seed-11/games-5/model_status.json').exists())

if __name__=='__main__':unittest.main()
