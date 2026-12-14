"""Keep test traffic separate from committed monitoring demonstrations."""
import pytest


@pytest.fixture(scope='session', autouse=True)
def isolated_logs(tmp_path_factory):
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv('LAB10_LOG_DIR', str(tmp_path_factory.mktemp('lab10-logs')))
        yield
