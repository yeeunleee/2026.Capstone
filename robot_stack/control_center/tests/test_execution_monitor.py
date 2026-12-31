from arm_feedback import ArmMonitor

def test_six_fresh_enabled_drivers_required():
    now=[100.];monitor=ArmMonitor(clock=lambda:now[0])
    assert not monitor.snapshot()['drivers_ready']
    for identifier in range(0x261,0x267):monitor.decode(identifier,bytes([0,0,0,0,0,0x40,0,0]))
    assert monitor.snapshot()['drivers_ready']
    monitor.decode(0x263,bytes([0,0,0,0,0,0x41,0,0]))
    assert not monitor.snapshot()['drivers_ready']
    monitor.decode(0x263,bytes([0,0,0,0,0,0,0,0]))
    assert not monitor.snapshot()['drivers_ready']
    monitor.decode(0x263,bytes([0,0,0,0,0,0x40,0,0]))
    now[0]+=.251
    assert not monitor.snapshot()['drivers_ready']
