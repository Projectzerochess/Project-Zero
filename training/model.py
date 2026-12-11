

"""
Project Zero - Neural Network
The policy and value network used by Project Zero.

Input:
    Chess board encoded as 18 planes of 8x8 values.

Outputs:
    Policy: scores for possible chess moves.
    Value: estimated position strength from -1 to +1.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


INPUT_PLANES = 18
BOARD_SIZE = 8
PROMOTION_TYPES = 5
POLICY_SIZE = 64 * 64 * PROMOTION_TYPES


class ResidualBlock(nn.Module):
    """A residual block that helps the network learn board patterns."""

    def __init__(self, channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1
        )
        self.bn1 = nn.BatchNorm2d(channels)

        self.conv2 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1
        )
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x

        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)

        x = x + identity
        return F.relu(x)


class ProjectZeroNet(nn.Module):
    """
    Project Zero's chess neural network.

    The policy head predicts promising moves.
    The value head evaluates the current position.
    """

    def __init__(self, channels=64, residual_blocks=4):
        super().__init__()

        self.input_conv = nn.Conv2d(
            INPUT_PLANES,
            channels,
            kernel_size=3,
            padding=1
        )
        self.input_bn = nn.BatchNorm2d(channels)

        self.residual_tower = nn.Sequential(
            *[
                ResidualBlock(channels)
                for _ in range(residual_blocks)
            ]
        )

        # Policy head
        self.policy_conv = nn.Conv2d(
            channels, 16, kernel_size=1
        )
        self.policy_bn = nn.BatchNorm2d(16)

        self.policy_fc1 = nn.Linear(16 * 8 * 8, 256)
        self.policy_fc2 = nn.Linear(256, POLICY_SIZE)

        # Value head
        self.value_conv = nn.Conv2d(
            channels, 8, kernel_size=1
        )
        self.value_bn = nn.BatchNorm2d(8)

        self.value_fc1 = nn.Linear(8 * 8 * 8, 128)
        self.value_fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = self.input_conv(x)
        x = self.input_bn(x)
        x = F.relu(x)

        x = self.residual_tower(x)

        # Predict move scores
        policy = self.policy_conv(x)
        policy = self.policy_bn(policy)
        policy = F.relu(policy)
        policy = torch.flatten(policy, start_dim=1)
        policy = F.relu(self.policy_fc1(policy))
        policy = self.policy_fc2(policy)

        # Evaluate the position
        value = self.value_conv(x)
        value = self.value_bn(value)
        value = F.relu(value)
        value = torch.flatten(value, start_dim=1)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))

        return policy, value


def create_model():
    """Create a fresh Project Zero neural network."""
    return ProjectZeroNet()


if __name__ == "__main__":
    model = create_model()

    example = torch.zeros(1, INPUT_PLANES, 8, 8)

    policy, value = model(example)

    print("Project Zero neural network created!")
    print("Policy output:", tuple(policy.shape))
    print("Value output:", tuple(value.shape))
