from src.agent import FinsightAgent


def test_calculation_route():
    assert FinsightAgent.is_calculation("Calculate 15% of 200")


def test_calculate_basic_arithmetic():
    assert FinsightAgent.calculate("200 + 15") == "215"


def test_calculate_percentage():
    assert float(FinsightAgent.calculate("15/100")) == 0.15


def test_calculation_rejects_code():
    try:
        FinsightAgent.calculate("__import__('os')")
    except ValueError:
        return
    raise AssertionError("unsafe expression was accepted")
