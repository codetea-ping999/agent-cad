"""Production-frame benchmark (agent_cad.bike.benchmark): data sanity and the reach check."""
from agent_cad.bike import benchmark as B


def test_data_sane():
    for f in B.FRAMES:
        assert 480 < f.stack < 640 and 350 < f.reach < 420, f
        assert 70 <= f.head_angle <= 74.5 and 72 <= f.seat_angle <= 76, f
        assert 45 < f.trail < 75, (f, f.trail)


def test_makers_converge_on_reach():
    # seven models from six makers: reach is a tight linear function of stack
    _, sd = B.reach_at_stack(530)
    assert sd < 6.0


def test_sizes_for_170cm():
    names = {f.brand for f in B.for_height(1695)}
    assert {"BMC", "Felt", "Cannondale"} <= names
    for f in B.for_height(1695):
        assert 525 <= f.stack <= 535 and 375 <= f.reach <= 380


def test_compare_flags_long_reach():
    rep = {"frame": {"stack": 529.3, "reach": 457.8, "seat_angle": 72.0}}
    c = B.compare(rep, 1695)
    assert c["reach_excess_sd"] > 10
