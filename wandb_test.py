import torch
import torch.nn as nn
import wandb

# Reproducibility
torch.manual_seed(42)

# Select computation device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Experiment configuration
config = {
    "learning_rate": 0.05,
    "epochs": 100,
    "optimizer": "SGD",
    "model": "Linear Regression"
}

# Initialize experiment
with wandb.init(
    project="dl-month-basics",
    name="linear-regression-01",
    config=config
) as run:

    # Generate training data
    X = torch.linspace(-2, 2, 100).reshape(-1, 1).to(device)

    Y = 3 * X + 2

    # Define model
    model = nn.Linear(1, 1).to(device)

    # Define loss function
    criterion = nn.MSELoss()

    # Define optimizer
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config["learning_rate"]
    )

    # Training loop
    for epoch in range(config["epochs"]):

        # Forward propagation
        predictions = model(X)

        # Calculate loss
        loss = criterion(predictions, Y)

        # Record current parameters
        weight = model.weight.item()
        bias = model.bias.item()

        # Log metrics
        run.log({
            "epoch": epoch + 1,
            "loss": loss.item(),
            "weight": weight,
            "bias": bias
        })

        # Clear previous gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update parameters
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch: {epoch+1}, "
                f"Loss: {loss.item():.8f}, "
                f"Weight: {weight:.5f}, "
                f"Bias: {bias:.5f}"
            )

    print("\nFinal learned parameters")
    print("Weight:", model.weight.item())
    print("Bias:", model.bias.item())