import csv
import json
import signal
from pathlib import Path

import psutil
import pytest
import torch

from spritegen.training.runner import (
    RunDir,
    RunLocked,
    RunSettings,
    RunState,
    StopController,
    TrainingDiverged,
    list_checkpoints,
    load_latest_checkpoint,
    lock_holder,
    run_lock,
    run_training,
    trim_log,
)


class ToyTask:
    """Kleinste mögliche Aufgabe: addiert in jedem Schritt Zufallszahlen auf einen Vektor."""

    device = torch.device("cpu")

    def __init__(self, hooks=None, nan_at=None):
        self.hooks = hooks or {}
        self.nan_at = nan_at

    def setup(self):
        torch.manual_seed(0)
        self.w = torch.zeros(3)

    def step(self, step):
        if step in self.hooks:
            self.hooks[step]()
        self.w += torch.randn(3)
        loss = torch.tensor(float("nan")) if step == self.nan_at else self.w.sum()
        return {"loss": loss}

    def state_dict(self):
        return {"w": self.w.clone()}

    def load_state_dict(self, state):
        self.w = state["w"].clone()

    def save_samples(self, directory, step):
        (directory / f"sample_{step}.txt").write_text("x")

    def snapshot(self):
        return {"w": self.w.clone()}

    def param_counts(self):
        return {"trainable": 3}


def settings(total=12, **kw):
    base = dict(total_steps=total, log_every=1, sample_every=4, ckpt_every=4, ckpt_minutes=1000, keep_ckpts=2,
                snapshot_every=6, poll_every=1)
    base.update(kw)
    return RunSettings(**base)


def train(path, task=None, total=12, **kw):
    stop_after = kw.pop("stop_after", None)
    return run_training(task or ToyTask(), path, settings(total, **kw), task_name="toy", stop_after=stop_after, log=lambda m: None)


def log_rows(path):
    with open(Path(path) / "log.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_uninterrupted_run_finishes_and_writes_everything(tmp_path):
    assert train(tmp_path / "r") == "fertig"
    run = RunDir(tmp_path / "r")
    state = RunState.load(run.state)
    assert (state.status, state.step, state.total_steps, state.sessions) == ("fertig", 12, 12, 1)
    assert state.params == {"trainable": 3} and state.train_seconds > 0
    assert [int(r["step"]) for r in log_rows(run.path)] == list(range(1, 13))
    assert (run.samples / "sample_4.txt").exists() and (run.samples / "sample_12.txt").exists()
    assert (run.snapshots / "step_00000006.pt").exists() and (run.snapshots / "step_00000012.pt").exists()
    assert not run.lock.exists() and not run.pause.exists()


def test_pause_and_resume_gives_exactly_the_same_result_as_an_uninterrupted_run(tmp_path):
    straight = ToyTask()
    train(tmp_path / "a", straight)

    resumed = ToyTask()
    assert train(tmp_path / "b", resumed, stop_after=5) == "pausiert"
    assert RunState.load(RunDir(tmp_path / "b").state).step == 5
    assert train(tmp_path / "b", resumed, stop_after=4) == "pausiert"
    assert train(tmp_path / "b", resumed) == "fertig"

    assert torch.equal(straight.w, resumed.w)
    rows_a, rows_b = log_rows(tmp_path / "a"), log_rows(tmp_path / "b")
    assert [r["loss"] for r in rows_a] == [r["loss"] for r in rows_b]
    state = RunState.load(RunDir(tmp_path / "b").state)
    assert state.sessions == 3 and state.status == "fertig"


def test_pause_file_pauses_and_is_removed(tmp_path):
    run = RunDir(tmp_path / "r")
    task = ToyTask(hooks={3: lambda: (run.path / "PAUSE").write_text("pause")})
    assert train(run.path, task) == "pausiert"
    state = RunState.load(run.state)
    assert state.step == 4 and state.status == "pausiert" and state.last_checkpoint == 4
    assert not run.pause.exists()
    assert [s for s, _ in list_checkpoints(run)] == [4]
    assert train(run.path) == "fertig"


def test_old_pause_file_does_not_block_resume(tmp_path):
    run = RunDir(tmp_path / "r")
    train(run.path, stop_after=3)
    run.pause.write_text("pause")
    assert train(run.path) == "fertig"


def test_ctrl_c_pauses_after_the_current_step(tmp_path):
    task = ToyTask(hooks={3: lambda: signal.raise_signal(signal.SIGINT)})
    assert train(tmp_path / "r", task) == "pausiert"
    assert RunState.load(RunDir(tmp_path / "r").state).step == 4
    assert train(tmp_path / "r") == "fertig"


def test_second_ctrl_c_aborts_but_keeps_the_last_checkpoint(tmp_path):
    def twice():
        signal.raise_signal(signal.SIGINT)
        signal.raise_signal(signal.SIGINT)

    with pytest.raises(KeyboardInterrupt):
        train(tmp_path / "r", ToyTask(hooks={6: twice}))
    run = RunDir(tmp_path / "r")
    state = RunState.load(run.state)
    assert state.status == "abgebrochen" and state.step == 4
    assert not run.lock.exists()
    assert train(run.path) == "fertig"


def test_stop_controller_restores_previous_handler():
    before = signal.getsignal(signal.SIGINT)
    with StopController(lambda m: None):
        assert signal.getsignal(signal.SIGINT) != before
    assert signal.getsignal(signal.SIGINT) == before


def test_checkpoint_rotation_keeps_only_the_newest(tmp_path):
    train(tmp_path / "r", total=20, ckpt_every=2, keep_ckpts=2)
    assert [s for s, _ in list_checkpoints(RunDir(tmp_path / "r"))] == [18, 20]


def test_crash_keeps_last_checkpoint_and_resume_does_not_duplicate_log_rows(tmp_path):
    def boom():
        raise RuntimeError("Absturz")

    with pytest.raises(RuntimeError):
        train(tmp_path / "r", ToyTask(hooks={9: boom}))
    run = RunDir(tmp_path / "r")
    state = RunState.load(run.state)
    assert (state.status, state.step) == ("abgestürzt", 8)
    assert len(log_rows(run.path)) == 9

    assert train(run.path) == "fertig"
    assert [int(r["step"]) for r in log_rows(run.path)] == list(range(1, 13))


def test_crash_before_first_checkpoint_restarts_with_a_clean_log(tmp_path):
    def boom():
        raise RuntimeError("Absturz")

    with pytest.raises(RuntimeError):
        train(tmp_path / "r", ToyTask(hooks={2: boom}))
    assert train(tmp_path / "r") == "fertig"
    assert [int(r["step"]) for r in log_rows(tmp_path / "r")] == list(range(1, 13))


def test_divergence_stops_without_saving_a_broken_checkpoint(tmp_path):
    with pytest.raises(TrainingDiverged):
        train(tmp_path / "r", ToyTask(nan_at=5), log_every=1)
    run = RunDir(tmp_path / "r")
    state = RunState.load(run.state)
    assert state.status == "divergiert" and state.step == 4
    assert [s for s, _ in list_checkpoints(run)] == [4]


def test_divergence_between_log_steps_is_caught_before_the_checkpoint(tmp_path):
    with pytest.raises(TrainingDiverged):
        train(tmp_path / "r", ToyTask(nan_at=7), log_every=100, ckpt_every=4)
    assert [s for s, _ in list_checkpoints(RunDir(tmp_path / "r"))] == [4]


def test_corrupt_latest_checkpoint_falls_back_to_the_previous_one(tmp_path):
    train(tmp_path / "r", stop_after=8)
    run = RunDir(tmp_path / "r")
    (step, newest), = list_checkpoints(run)[-1:]
    newest.write_bytes(b"kaputt")
    messages = []
    checkpoint = load_latest_checkpoint(run, torch.device("cpu"), messages.append)
    assert checkpoint["step"] == 4 and "nicht lesbar" in messages[0]
    assert train(run.path) == "fertig"


def test_lock_blocks_second_process_and_stale_lock_is_taken_over(tmp_path):
    lock = tmp_path / "run.lock"
    with run_lock(lock):
        assert lock_holder(lock) == psutil.Process().pid
        with pytest.raises(RunLocked):
            with run_lock(lock):
                pass
    assert not lock.exists()

    lock.write_text(json.dumps({"pid": 2**31 - 5, "started": 0.0}))
    with run_lock(lock):
        assert lock_holder(lock) == psutil.Process().pid


def test_lock_of_a_reused_pid_is_not_mistaken_for_a_running_run(tmp_path):
    lock = tmp_path / "run.lock"
    lock.write_text(json.dumps({"pid": psutil.Process().pid, "started": psutil.Process().create_time() - 3600}))
    assert lock_holder(lock) is None
    lock.write_text("kein json")
    assert lock_holder(lock) is None


def test_running_trainer_holds_the_lock(tmp_path):
    seen = []
    run = RunDir(tmp_path / "r")
    train(run.path, ToyTask(hooks={2: lambda: seen.append(lock_holder(run.lock))}))
    assert seen == [psutil.Process().pid]


def test_samples_and_snapshots_do_not_count_as_training_time(tmp_path):
    import time

    class SlowSamples(ToyTask):
        def save_samples(self, directory, step):
            time.sleep(0.25)

        def snapshot(self):
            time.sleep(0.25)
            return super().snapshot()

    assert train(tmp_path / "r", SlowSamples(), total=8, sample_every=2, snapshot_every=4) == "fertig"
    state = RunState.load(RunDir(tmp_path / "r").state)
    assert state.train_seconds < 0.5  # fünf Beispielbögen und drei Snapshots dauern zusammen über 2 s
    assert float(log_rows(tmp_path / "r")[-1]["train_seconds"]) < 0.5


def test_trim_log_removes_rows_after_the_resume_step(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text("step,train_seconds,loss\n1,0.1,1\n2,0.2,1\n3,0.3,1\n", encoding="utf-8")
    trim_log(path, 2)
    assert path.read_text(encoding="utf-8").splitlines()[1:] == ["1,0.1,1", "2,0.2,1"]
    trim_log(tmp_path / "gibt-es-nicht.csv", 2)
