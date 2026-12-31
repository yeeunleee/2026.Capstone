import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from safety import ControlGate
import pytest

def test_watchdog_drops_stale_motion():
    now=[100.];g=ControlGate(lambda:now[0]);g.arm('a',True);g.command('a',.1,.2)
    assert g.tick(True)==(.1,.2)
    now[0]+=.36
    assert g.tick(True)==(0.,0.)

def test_fault_disarms_and_cannot_resume():
    g=ControlGate();g.arm('a',True);g.command('a',.1,0)
    assert g.tick(False)==(0.,0.)
    with pytest.raises(ValueError):g.command('a',.1,0)

def test_limits_and_ownership():
    g=ControlGate();g.arm('a',True)
    for v in [float('nan'),float('inf'),20.,True]:
        with pytest.raises(ValueError):g.command('a',v,0)
    with pytest.raises(ValueError):g.arm('b',True)
    with pytest.raises(ValueError):g.command('b',.1,0)

def test_idle_expiry_and_fault_arm():
    now=[100.];g=ControlGate(lambda:now[0])
    with pytest.raises(ValueError):g.arm('a',False)
    g.arm('a',True);now[0]+=11
    assert g.tick(True)==(0.,0.) and g.owner is None
