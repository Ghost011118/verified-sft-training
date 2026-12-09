"""Independent dependency walk, numerical checks, and negative controls."""
import torch

from model import Decoder, compile_plan, objective


def ancestors(targets, windows):
    states = [set(targets)]
    for window in reversed(windows):
        required = set()
        for pos in states[-1]:
            for earlier in range(pos + 1):
                if window is None or pos - earlier < window:
                    required.add(earlier)
        states.append(required)
    return list(reversed(states))


def agreement():
    torch.manual_seed(3253)
    targets = (6, 14, 15, 32, 41)
    tokens = torch.randint(256, (2, 64))
    outputs = torch.randint(256, (2, len(targets)))
    cases = ((None, None, None, None), (1, 1, 1, 1), (5, 7, 4, 9), (5, None, 4, None))
    for windows in cases:
        model = Decoder(depth=4, width=32).double()
        expected = ancestors(targets, windows)
        plan = compile_plan(tokens.shape[1], targets, windows, "live")
        assert set(plan.positions.tolist()) == expected[0]
        assert [layer.rows for layer in plan.layers] == [len(x) for x in expected[1:]]
        assert [layer.keys for layer in plan.layers] == [len(x) for x in expected[:-1]]
        full = compile_plan(tokens.shape[1], targets, windows, "full")
        base, filtered = model(tokens, full), model(tokens, plan)
        torch.testing.assert_close(base, filtered, rtol=1e-10, atol=1e-10)
        left = torch.autograd.grad(objective(model, tokens, outputs, full), model.parameters())
        right = torch.autograd.grad(objective(model, tokens, outputs, plan), model.parameters())
        for a, b in zip(left, right):
            torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)

    # Removing a required edge changes the result under deterministic shared weights.
    wide = compile_plan(tokens.shape[1], targets, (9, 9, 9, 9), "full")
    narrow = compile_plan(tokens.shape[1], targets, (1, 1, 1, 1), "live")
    assert float((model(tokens, wide) - model(tokens, narrow)).detach().abs().max()) > 1e-4
    # Change only position embedding lookup, with identical token selection and attention.
    sparse = compile_plan(tokens.shape[1], (32, 41), (2, 2, 2, 2), "live")
    baseline = model(tokens, sparse).detach()

    def renumber_position_lookup(_, args):
        return (torch.arange(len(args[0]), device=args[0].device),)

    with model.position.register_forward_pre_hook(renumber_position_lookup):
        shifted = model(tokens, sparse).detach()
    assert float((baseline - shifted).abs().max()) > 1e-4


if __name__ == "__main__":
    torch.set_num_threads(1)
    agreement()
    print("Four attention schedules match dense logits and every parameter gradient.")
    print("Independent dependency walk and both negative controls passed.")
