"""Run an isolated training and validation cycle without VOC or pretrained weights."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

from SSD_training import train_model


class TrainingTest(unittest.TestCase):
    @patch("torch.cuda.is_available", return_value=False)
    def test_epoch_bounds_and_final_checkpoint(self, _):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        batch = (torch.ones(1, 2), [torch.zeros(1, 1)])
        phases = []

        def loss(pred, targets):
            phases.append((model.training, torch.is_grad_enabled()))
            return (pred - targets[0]).square().mean(), pred.new_zeros(())

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            train_model(model, {"train": [batch], "val": [batch]}, loss,
                        optimizer, 3, 5, output, 10)
            logs = pd.read_csv(output / "log_output.csv")
            self.assertEqual(logs.epoch.tolist(), [4, 5])
            self.assertTrue(pd.isna(logs.val_loss.iloc[0]))
            self.assertEqual(phases, [(True, True), (True, True), (False, False)])
            self.assertEqual([p.name for p in output.glob("*.pth")], ["ssd300_5.pth"])


if __name__ == "__main__":
    unittest.main()
