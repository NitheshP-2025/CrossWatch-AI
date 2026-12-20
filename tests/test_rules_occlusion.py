from src.occlusion import is_hidden, occluders_from_objs
from src.rules import Obj, RuleConfig, Scene, evaluate, required_decel
import json

SCENE = Scene(json.load(open("data/calib_siteA.json"))["scene"])
CFG = RuleConfig()


def veh(i, cls, x, y, kmh, vx=None):
    return Obj(i, cls, x, y, kmh, 1.0, 0.9, 10, kmh / 3.6 if vx is None else vx)


def test_required_decel_example():
    assert abs(required_decel(50, 25) - 3.86) < 0.02  # ~3.9 m/s^2 -> rule fires (> 3.4)


def test_bus_hides_pedestrian_but_car_free_view_does_not():
    rider, ped = Obj(1, "motorcycle", 20, 1.75), Obj(2, "person", 42, 8.3)
    bus = Obj(3, "bus", 33, 5.25)
    assert is_hidden((20, 1.75), (42, 8.3), occluders_from_objs([rider, ped, bus], 1))
    assert not is_hidden((20, 1.75), (42, 8.3), occluders_from_objs([rider, ped], 1))


def test_r1_fires_only_when_people_present_and_fast():
    ped = Obj(2, "person", 42, 8.3, 0, 1, 0.9, 10)
    assert [a.rule for a in evaluate(0, [veh(1, "motorcycle", 20, 1.75, 50), ped], SCENE, CFG).alerts] == ["R1"]
    assert evaluate(0, [veh(1, "motorcycle", 20, 1.75, 50)], SCENE, CFG).alerts == []
    assert evaluate(0, [veh(1, "motorcycle", 20, 1.75, 20), ped], SCENE, CFG).alerts == []


def test_r2_fires_with_bus_hiding_waiting_pedestrian():
    objs = [veh(1, "motorcycle", 20, 1.75, 25), Obj(2, "person", 42, 8.3, 0, 1, 0.9, 10), Obj(3, "bus", 33, 5.25, 0, 1, 0.9, 10)]
    assert "R2" in [a.rule for a in evaluate(0, objs, SCENE, CFG).alerts]


def test_r3_multiple_threat():
    objs = [veh(1, "motorcycle", 15, 1.75, 50), Obj(3, "car", 37, 5.25, 0, 1, 0.9, 10), Obj(2, "person", 42, 4.0, 1.3, 1, 0.9, 10)]
    r3 = [a for a in evaluate(0, objs, SCENE, CFG).alerts if a.rule == "R3"]
    assert r3 and r3[0].detail["required_decel"] > CFG.decel_thr


def test_low_confidence_is_muted_not_alerted():
    bad = Obj(1, "motorcycle", 20, 1.75, 50, 15.0, 0.9, 10, 13.9)  # speed error 15 km/h
    fe = evaluate(0, [bad, Obj(2, "person", 42, 8.3, 0, 1, 0.9, 10)], SCENE, CFG)
    assert fe.alerts and all(a.muted and a.rule == "LOWCONF" for a in fe.alerts)
    fe = evaluate(0, [veh(1, "motorcycle", 20, 1.75, 50), Obj(2, "person", 42, 8.3, 0, 1, 0.9, 10)], SCENE, CFG, visibility=0.2)
    assert all(a.muted for a in fe.alerts)
