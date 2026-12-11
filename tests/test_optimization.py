import torch

from protect.optimization import (
    project_perturbation,
    apply_blue_perturbation
)


def main():

    values = torch.tensor(
        [-0.5, -0.1, 0.0, 0.1, 0.5]
    )

    projected = project_perturbation(values)

    assert projected.abs().max() <= 0.25

    print("Projection constraint: PASS")

    frames = torch.full((2, 3, 96, 96), 0.5)
    delta = torch.full((1, 1, 96, 96), 0.1)

    modified = apply_blue_perturbation(
        frames, delta
    )

    assert modified.shape == frames.shape

    assert torch.equal(
        modified[:, :2], frames[:, :2]
    )

    assert modified.min() >= 0
    assert modified.max() <= 1

    assert torch.allclose(
        modified[:, 2],
        torch.full_like(modified[:, 2], 0.6)
    )

    print("Video shape: PASS")
    print("Red channel unchanged: PASS")
    print("Green channel unchanged: PASS")
    print("Blue channel modification: PASS")
    print("Pixel range: PASS")
    print("All constraint tests passed.")

def test_adam_loop():

    x = torch.tensor([2.0], requires_grad=True)
    optimizer = torch.optim.Adam([x], lr=0.009)

    initial_loss = x.square().mean().item()

    for step in range(120):

        optimizer.zero_grad()

        loss = x.square().mean()

        loss.backward()

        optimizer.step()

    final_loss = x.square().mean().item()

    assert torch.isfinite(x).all()
    assert final_loss < initial_loss

    print("Adam iteration test: PASS")
    print("Initial loss:", initial_loss)
    print("Final loss:", final_loss)

if __name__ == "__main__":
    main()
    test_adam_loop()
