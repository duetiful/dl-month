import torch
import torch.nn as nn
import wandb

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

learning_rates = [
    0.001, 0.01, 0.05,
    0.1, 0.5, 0.7, 0.8
]

X = torch.linspace(-2, 2, 100).reshape(-1, 1).to(device)
Y = 3 * X + 2

for lr in learning_rates:

    # Identical initialization for every experiment
    torch.manual_seed(42)

    with wandb.init(
        project="dl-month-basics",
        name=f"LR-{lr}",
        group="learning-rate-experiment",
        config={
            "learning_rate": lr,
            "epochs": 100,
            "optimizer": "SGD"
        }
    ) as run:

        model = nn.Linear(1, 1).to(device)

        criterion = nn.MSELoss()

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr
        )

        for epoch in range(100):

            predictions = model(X)

            loss = criterion(predictions, Y)

            optimizer.zero_grad()

            loss.backward()

            run.log({
                "epoch": epoch + 1,
                "loss": loss.item(),
                "weight": model.weight.item(),
                "bias": model.bias.item(),
                "weight_gradient": model.weight.grad.item(),
                "bias_gradient": model.bias.grad.item()
            })

            optimizer.step()

        print(f"\nLearning Rate: {lr}")
        print(f"Final Weight: {model.weight.item():.8f}")
        print(f"Final Bias: {model.bias.item():.8f}")

        with torch.no_grad():
            final_loss = criterion(model(X), Y)

        print(f"Final Loss: {final_loss.item():.8e}")

        run.summary["final_loss"] = final_loss.item()