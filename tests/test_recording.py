from gesture_bc.teleop.recording import RecordingProgress


def attributes(seed: int, success: bool) -> dict:
    return {"seed": seed, "success": success, "num_steps": 100}


def test_new_session_starts_with_the_first_scene():
    progress = RecordingProgress.from_attributes(range(0, 10), [])
    assert progress.next_seed() == 0 and progress.num_done == 0


def test_failed_attempt_repeats_the_same_scene():
    progress = RecordingProgress(range(0, 10))
    progress.add(0, success=False)
    assert progress.next_seed() == 0
    progress.add(0, success=True)
    assert progress.next_seed() == 1
    assert progress.attempts[0] == 2


def test_resume_skips_finished_scenes():
    previous = [
        attributes(0, True),
        attributes(1, False),
        attributes(1, True),
        attributes(2, False),
    ]
    progress = RecordingProgress.from_attributes(range(0, 10), previous)
    assert progress.next_seed() == 2  # scene 2 failed once and is still to do
    assert progress.num_done == 2
    assert progress.attempts[1] == 2 and progress.attempts[2] == 1


def test_a_larger_target_continues_where_the_pilot_ended():
    pilot = [attributes(seed, True) for seed in range(10)]
    assert RecordingProgress.from_attributes(range(0, 10), pilot).next_seed() is None
    assert RecordingProgress.from_attributes(range(0, 100), pilot).next_seed() == 10
