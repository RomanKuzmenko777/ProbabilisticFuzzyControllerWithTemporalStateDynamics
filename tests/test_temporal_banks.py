import itertools
import random
import unittest
from collections import defaultdict
from unittest.mock import patch
from src.experiments import r29f_fast_search as fast
from src.experiments.mean_field_pfc import MICROSTATES, TERMS, TRANSITIONS, MeanFieldPFC, decode_pfc_occupancies, occupancy, propagate_mass
from src.fuzzy.source_fis import load_supplied_fis_profile
from src.stochastic.source_virtual_actuator import ElementaryActuator, csharp_cf_to_probability


class MeanFieldPFCTests(unittest.TestCase):
    def test_transition_endpoints_and_reachable_state_closure(self):
        seen={("PE",0,0)}
        frontier=list(seen)
        while frontier:
            state=frontier.pop()
            for alpha in (-1,1):
                actuator=ElementaryActuator(); actuator.state,actuator.Ip,actuator.Ia=state
                actuator.process_input(alpha); nxt=(actuator.state,actuator.Ip,actuator.Ia)
                self.assertEqual(nxt,TRANSITIONS[state][0 if alpha==-1 else 1])
                if nxt not in seen: seen.add(nxt); frontier.append(nxt)
        self.assertEqual(seen,set(MICROSTATES))
        for alpha,p in ((-1,0.0),(1,1.0)):
            for state in MICROSTATES:
                mass={s:float(s==state) for s in MICROSTATES}
                advanced,_=propagate_mass(mass,p)
                self.assertEqual([s for s,x in advanced.items() if x>0], [TRANSITIONS[state][0 if alpha==-1 else 1]])

    def test_transition_rows_and_long_mass_conservation(self):
        mass={s:float(s==MICROSTATES[0]) for s in MICROSTATES}
        for i in range(200):
            p=(i%17)/16
            mass,error=propagate_mass(mass,p)
            self.assertAlmostEqual(error,0.0,places=13)
            self.assertAlmostEqual(sum(mass.values()),1.0,places=12)
            self.assertTrue(all(v>=0 for v in mass.values()))
            for state in MICROSTATES:
                minus,plus=TRANSITIONS[state]
                self.assertEqual(sum((1-p if s==minus else 0)+(p if s==plus else 0) for s in MICROSTATES),1.0)

    def test_dynamic_program_equals_all_sign_sequences(self):
        ps=(.17,.63,.42,.91)
        mass={s:float(s==MICROSTATES[0]) for s in MICROSTATES}
        for p in ps: mass,_=propagate_mass(mass,p)
        exhaustive=defaultdict(float)
        for signs in itertools.product((-1,1),repeat=len(ps)):
            state=MICROSTATES[0]; weight=1.0
            for alpha,p in zip(signs,ps):
                weight*=p if alpha==1 else 1-p
                state=TRANSITIONS[state][0 if alpha==-1 else 1]
            exhaustive[state]+=weight
        for state in MICROSTATES: self.assertAlmostEqual(mass[state],exhaustive[state],places=14)

    def test_large_seeded_bank_mc_converges_to_mean_field(self):
        ps=(.25,.75,.4,.65,.15,.9,.3)
        expected={s:float(s==MICROSTATES[0]) for s in MICROSTATES}
        for p in ps: expected,_=propagate_mass(expected,p)
        rng=random.Random(161601); counts=defaultdict(int); n=12000
        for _ in range(n):
            state=MICROSTATES[0]
            for p in ps:
                state=TRANSITIONS[state][0 if rng.random()>p else 1]
            counts[state]+=1
        for state in MICROSTATES:
            self.assertLessEqual(abs(counts[state]/n-expected[state]),.02)

    def test_controller_no_rng_selection_and_output_equations(self):
        profile=load_supplied_fis_profile(); ctrl=MeanFieldPFC(profile,.16,.35,True)
        confidences=tuple((t,1.0 if t=="pMedium" else 0.0) for t in TERMS)
        with patch("random.random",side_effect=AssertionError("mean-field must not draw")), \
             patch("random.Random.random",side_effect=AssertionError("mean-field must not draw")):
            for _ in range(4): output=ctrl.command_from_confidences(confidences)
        self.assertEqual(ctrl.random_draws,0)
        self.assertFalse(ctrl.diagnostics["startup_selection_override"])
        self.assertEqual(ctrl.diagnostics["selected_term"],"pMedium")
        self.assertEqual(ctrl.diagnostics["selection_basis"],"active_fraction")
        self.assertAlmostEqual(sum(ctrl.mass["pMedium"].values()),1.0)
        self.assertLessEqual(ctrl.diagnostics["max_abs_mass_conservation_error"],1e-14)
        expected=.16*abs(ctrl.diagnostics["evidence_state"])*ctrl.diagnostics["reliability"]*85
        self.assertAlmostEqual(output,expected)

    def test_zero_active_endpoint_and_conservation_diagnostics(self):
        ctrl=MeanFieldPFC(load_supplied_fis_profile(),.12,.7,True)
        conf=tuple((t,0.0) for t in TERMS)
        ctrl.command_from_confidences(conf)
        self.assertTrue(ctrl.diagnostics["zero_active_all_terms"])
        self.assertTrue(all(abs(v)<1e-14 for v in ctrl.diagnostics["mass_conservation_error"].values()))
        self.assertEqual(ctrl.random_draws,0)
