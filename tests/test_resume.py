import pytest

from ttransfer.pipeline import Context, all_questions, api_stage
from ttransfer.synthetic import MockTransport


def test_resume_after_interruption(ctx, run_api, prices_path):
    total = 2 * 40 * 11
    t1 = MockTransport(ctx.questions(), interrupt_after=137)
    with pytest.raises(KeyboardInterrupt):
        run_api("generate", transport=t1)

    # Restart from disk with fresh store objects: only the remaining requests are sent.
    ctx2 = Context.create(ctx.cfg, ctx.paths, fsync=False)
    assert len(ctx2.stores.main.records()) + len(ctx2.stores.samples.records()) == 137
    t2 = MockTransport(ctx2.questions())
    api_stage(ctx2, "generate", all_questions(ctx2), transport=t2, confirm=True, max_requests=10 ** 6,
              max_usd=10 ** 6, prices_path=prices_path, sleep=lambda s: None, log=lambda *_: None)
    assert len(t2.posts) == total - 137
    ctx3 = Context.create(ctx.cfg, ctx.paths, fsync=False)
    assert len(ctx3.stores.main.records()) + len(ctx3.stores.samples.records()) == total
