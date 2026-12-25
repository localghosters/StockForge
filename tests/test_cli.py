import secretshield

import contextlib
import io

import stockforge


def _run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = stockforge.main(argv)
    return code, buf.getvalue()


def test_version_and_help():
    code, out = _run(["--version"])
    assert code == 0 and out.strip() == f"StockForge {stockforge.__version__}"
    for argv in ([], ["help"], ["--help"]):
        code, out = _run(argv)
        assert code == 0 and "signals" in out and "track" in out and "dashboard" in out
        assert "select" in out


def test_unknown_command_is_an_error_with_help():
    code, out = _run(["frobnicate"])
    assert code == 2 and "unknown command" in out and "usage" in out


def test_doctor_reports_the_environment_and_returns_an_exit_code():
    code, out = _run(["doctor"])
    assert code in (0, 1) and "Python" in out and "pandas" in out and "writable" in out


def test_commands_pass_their_arguments_through_and_return_their_exit_code():
    for cmd in ("signals", "track", "select"):
        code, out = _run([cmd, "--help"])
        assert code == 0 and "usage" in out.lower()
    # a command that fails cleanly returns non-zero instead of raising
    code, out = _run(["track", "--log", "/definitely/not/here.csv"])
    assert code == 1 and "Cannot track yet" in out


def test_every_documented_command_maps_to_an_importable_module():
    import importlib
    for cmd, (module, _) in stockforge.MODULES.items():
        if cmd in ("backtest", "robustness", "lookback", "walkforward", "scorecard", "bandstudy"):
            continue                                           # these import yfinance/matplotlib at load
        assert importlib.import_module(module)
