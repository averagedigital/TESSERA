import torch
from baseline.dialogue import Dialogue


def test_parallel_and_streamed_slots():
    torch.manual_seed(17)
    m = Dialogue(32, [2, 4, 3], d=8)
    x = torch.randint(0, 32, (2, 5, 2, 9))
    logits = m(x)
    assert logits.shape == (2, 5, 3, 4)
    assert (logits[:, :, 0, 2:] < -1e6).all()
    state = None
    for i, event in enumerate(x.unbind(1)):
        out, state = m.step(event, state)
        torch.testing.assert_close(out, logits[:, i], atol=1e-5, rtol=1e-5)
        assert all(t.shape == (2, 3, 8) for t in state)
    torch.testing.assert_close(m(x[:, :3]), logits[:, :3])
    logits[:, -1, :, 0].sum().backward()
    assert m.word.weight.grad.abs().sum() > 0


def test_correction_prioritizes_new_fact_without_training_teacher():
    from baseline.dialogue import correction_loss

    y = torch.tensor([[[0], [1], [1], [2], [-1]]])
    logits = torch.zeros(1, 5, 1, 3, requires_grad=True)
    teacher = logits.detach().clone().requires_grad_()
    loss = correction_loss(logits, y, teacher)
    expected = .05 * (torch.log(torch.tensor(3.)) + torch.log1p(torch.exp(torch.tensor(1.))))
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert teacher.grad is None
    assert logits.grad[0, 3, 0, 2] < 0
    assert logits.grad[0, 3, 0, 1] > logits.grad[0, 3, 0, 0] > 0
    torch.testing.assert_close(logits.grad[0, [0, 1, 2, 4]], torch.zeros(4, 1, 3))


def test_correction_preserves_unmodified_fields_and_ignores_padding():
    from baseline.dialogue import correction_loss

    y = torch.tensor([[[1], [1], [-1]]])
    student = torch.zeros(1, 3, 1, 3, requires_grad=True)
    reference = torch.tensor([0., 4., 0.]).expand_as(student)
    loss = correction_loss(student, y, reference)
    assert loss.isfinite() and loss > 0
    loss.backward()
    assert (student.grad[:, :2, :, 1] < 0).all()
    assert not student.grad[:, 2].any()
    assert correction_loss(student, torch.full_like(y, -1), reference).item() == 0
