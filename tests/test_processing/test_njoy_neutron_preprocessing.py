"""Regression controls for batch-scoped neutron tape reuse (mocked NJOY)."""

from pathlib import Path
import pickle
import sys

import pytest

from analyzer.parsers.njoy_parser import NjoyParser
from analyzer.runners.njoy_runner import NjoyRunner
from processing.backends.njoy_processor import NjoyProcessor
from processing.core.config import AceGenerationConfig
from processing.deck_builders.ace_builder import build_ace_neutron_prefix
from processing.deck_builders.leapr_builder import build_analysis_neutron_prefix
from processing.pipelines.ace_pipeline import UniversalAcePipeline


@pytest.fixture
def processor(tmp_path, monkeypatch):
    base = tmp_path / "source.endf"
    base.write_bytes(b"neutron")
    p = NjoyProcessor(sys.executable, str(tmp_path / "scratch"))
    calls = []

    def native(run_dir, deck):
        inputs = {x.name: x.read_bytes() for x in run_dir.glob("tape*")}
        calls.append((deck, inputs, run_dir))
        if "reconr\n" in deck:
            assert inputs["tape20"] == base.read_bytes()
            if "acer\n" not in deck:
                for name in ("tape23", "tape25", "tape22"):
                    (run_dir / name).write_bytes(inputs["tape20"] + name.encode())
        if "acer\n" in deck:
            if "reconr\n" not in deck:
                assert inputs["tape25"] == base.read_bytes() + b"tape25"
                assert inputs["tape22"] == base.read_bytes() + b"tape22"
                # A worker can modify its sandbox; the retained cache stays intact.
                (run_dir / "tape22").write_bytes(b"modified")
            (run_dir / "tape40").write_bytes(inputs["tape70"] + b"ace")
            (run_dir / "tape41").write_bytes(b"xsdir")
        return "mock NJOY"

    monkeypatch.setattr(p, "_run_deck", native)
    return p, base, calls


def test_cache_exact_prefix_and_cleanup(processor):
    p, base, calls = processor
    prefix = build_ace_neutron_prefix(1001, 125, 296.)
    with p.prepare_ace_preprocessing(base, 1001, 125, 296.) as token:
        cache = pickle.loads(pickle.dumps(token))
        names = ("tape25", "tape22")
        inputs = cache.inputs(base, p.njoy_exec, prefix, names)
        assert list(inputs) == list(names)
        assert calls[0][0] == prefix + "stop\n"
        assert not calls[0][2].exists()
        with pytest.raises(RuntimeError, match="batch inputs"):
            cache.inputs(base, p.njoy_exec, prefix + "different", names)
        paths = list(map(Path, inputs.values()))
        assert all(path.is_file() for path in paths)
    assert all(not path.exists() for path in paths)


def test_same_path_replacement_and_failure(processor):
    p, base, calls = processor
    prefix = build_analysis_neutron_prefix(125, 296.)
    with pytest.raises(RuntimeError, match="batch inputs"):
        with p._prepare_neutron_preprocessing(base, prefix, ("tape23",)) as token:
            replacement = base.with_suffix(".new")
            replacement.write_bytes(b"changed")
            replacement.replace(base)
            token.inputs(base, p.njoy_exec, prefix, ("tape23",))
    assert not list(p.temp_dir.iterdir())
    with p._prepare_neutron_preprocessing(base, prefix, ("tape23",)) as token:
        path = Path(token.inputs(base, p.njoy_exec, prefix, ("tape23",))["tape23"])
        assert path.read_bytes() == b"changedtape23"
        path.write_bytes(b"tampered")
        with pytest.raises(RuntimeError, match="retained preprocessing"):
            token.inputs(base, p.njoy_exec, prefix, ("tape23",))
    assert not list(p.temp_dir.iterdir())


def test_missing_prefix_tape_cleans(processor, monkeypatch):
    p, base, _ = processor
    monkeypatch.setattr(p, "_run_deck", lambda *_: "mock")
    with pytest.raises(FileNotFoundError, match="tape23"):
        with p._prepare_neutron_preprocessing(base, "prefix\n", ("tape23",)):
            pytest.fail("Incomplete prefix must not be dispatched.")
    assert not list(p.temp_dir.iterdir())


def test_ace_public_pipeline_shared_prefix(processor, monkeypatch, tmp_path):
    p, base, calls = processor
    monkeypatch.setattr("processing.orchestrators.njoy_batch.NjoyProcessor", lambda **_: p)
    monkeypatch.setattr("processing.validators.endf_validator.EndfValidator.validate_tsl_temperature",
                        lambda *_, **__: None)
    config = AceGenerationConfig(str(base), 1001, 125, 125, 296., 0, 1, 5.,
                                 ".00t", 1001, 0, 0, 125, 1)
    tapes = {}
    for i in range(3):
        path = tmp_path / f"sample_{i}.endf"
        path.write_bytes(str(i).encode())
        tapes[str(i)] = str(path)
    pipeline = UniversalAcePipeline(sys.executable, n_jobs=1, max_in_flight=1)
    baseline = pipeline.run(tapes, str(tmp_path / "full"), config, save_njoy_input=True)
    assert len(calls) == 3 and all("reconr\n" in deck for deck, _, _ in calls)
    calls.clear()
    cached = pipeline.run(tapes, str(tmp_path / "cached"), config, save_njoy_input=True,
                          reuse_neutron_preprocessing=True)
    assert list(cached) == list(baseline) == list(tapes)
    assert len(calls) == 4
    assert "reconr\n" in calls[0][0] and "acer\n" not in calls[0][0]
    assert all("reconr\n" not in d and "acer\n" in d for d, _, _ in calls[1:])
    for key in tapes:
        assert Path(cached[key]).read_bytes() == Path(baseline[key]).read_bytes()
    assert (tmp_path / "cached/njoy_ace.inp").read_bytes() == (tmp_path / "full/njoy_ace.inp").read_bytes()
    assert not list(p.temp_dir.iterdir())


def test_analyzer_policy_and_lifetime(processor, monkeypatch):
    p, base, calls = processor
    runner = NjoyRunner.__new__(NjoyRunner)
    runner.processor = p
    runner.temperature = 296.
    p.base_endf_file = str(base)
    p.base_mat = 125
    p._leapr_template = object()
    enabled = {"reuse_neutron_preprocessing": True}
    parser = NjoyParser()
    for opts, count in [({}, 3), (enabled, 1), ({**enabled, "_njoy_leapr_only": True}, 3),
                        ({**enabled, "_njoy_prepare_only": True}, 3)]:
        with runner.analysis_batch(opts, parser, count) as result:
            assert result == opts
    assert calls == []
    with pytest.raises(ValueError, match="consumer failure"):
        with runner.analysis_batch(enabled, parser, 3) as options:
            token = options["_preprocessing"]
            assert token.inputs(base, p.njoy_exec, token.prefix, ("tape23",))
            raise ValueError("consumer failure")
    assert len(calls) == 1
    assert not list(p.temp_dir.iterdir())
    assert "_preprocessing" not in enabled


def test_analysis_tail_preserves_sample_specific_modules(processor):
    from types import SimpleNamespace
    from processing.deck_builders.leapr_builder import build_analysis_deck

    p, base, calls = processor
    p.base_endf_file = str(base)
    p.base_mat = 125
    p._leapr_template = SimpleNamespace(
        material_info={"mat": 7}, principal_scatterer={"npr": 2, "iel": 0},
    )
    leapr = "leapr\n24 /NOUT\n'fixture'/\nstop\n"
    expected = build_analysis_deck(base_mat=125, leapr_mat=7, temperature=296.,
                                   leapr_module_text=leapr, thermr_natom=2)
    with p._execute_analysis_deck(leapr, 296., 5., .05, 16):
        pass
    assert calls[-1][0] == expected
    with p.prepare_analysis_preprocessing(296.) as token:
        with p._execute_analysis_deck(leapr, 296., 5., .05, 16, _preprocessing=token):
            pass
        deck, inputs, _ = calls[-1]
        assert deck == expected[len(token.prefix):]
        assert inputs == {"tape23": b"neutrontape23"}
        with pytest.raises(RuntimeError, match="batch inputs"):
            with p._execute_analysis_deck(leapr, 297., 5., .05, 16, _preprocessing=token):
                pytest.fail("Different temperature cannot reuse the prefix.")
    assert not list(p.temp_dir.iterdir())


def test_ace_cache_is_shared_by_real_process_workers(tmp_path, monkeypatch):
    """Use a fake executable, not monkeypatched worker methods, across loky."""
    from parallel_execution import resolve_n_jobs

    if resolve_n_jobs(2) != 2:
        pytest.skip("Two allocated process workers required.")
    trace = tmp_path / "trace"
    trace.mkdir()
    executable = tmp_path / "fake_njoy"
    executable.write_text(
        f"#!{sys.executable}\n"
        "from pathlib import Path\n"
        "import os, sys, uuid, time\n"
        "deck = sys.stdin.read()\n"
        f"trace = Path({str(trace)!r})\n"
        "if 'reconr\\n' in deck:\n"
        "    assert Path('tape20').read_bytes() == b'base'\n"
        "    Path('tape25').write_bytes(b'endf')\n"
        "    Path('tape22').write_bytes(b'pendf')\n"
        "    kind = 'prefix'\n"
        "else:\n"
        "    assert Path('tape25').read_bytes() == b'endf'\n"
        "    assert Path('tape22').read_bytes() == b'pendf'\n"
        "    Path('tape22').write_bytes(b'private change')\n"
        "    Path('tape40').write_bytes(Path('tape70').read_bytes() + b'ace')\n"
        "    Path('tape41').write_bytes(b'index')\n"
        "    time.sleep(.15)\n"
        "    kind = 'tail'\n"
        "(trace / (kind + '_' + uuid.uuid4().hex)).write_text(str(os.getppid()))\n"
    )
    executable.chmod(0o755)
    base = tmp_path / "base.endf"
    base.write_bytes(b"base")
    config = AceGenerationConfig(str(base), 1001, 125, 125, 296., 0, 1, 5.,
                                 ".00t", 1001, 0, 0, 125, 1)
    monkeypatch.setattr("processing.validators.endf_validator.EndfValidator.validate_tsl_temperature",
                        lambda *_, **__: None)
    tapes = {}
    for i in range(4):
        path = tmp_path / f"tsl_{i}.endf"
        path.write_bytes(str(i).encode())
        tapes[str(i)] = str(path)
    pipeline = UniversalAcePipeline(str(executable), n_jobs=2)
    result = pipeline.run(tapes, str(tmp_path / "ace"), config,
                          reuse_neutron_preprocessing=True)
    assert list(result) == list(tapes)
    assert len(list(trace.glob("prefix_*"))) == 1
    assert len(list(trace.glob("tail_*"))) == 4
    for i, (key, path) in enumerate(result.items()):
        assert Path(path).read_bytes() == str(i).encode() + b"ace"
