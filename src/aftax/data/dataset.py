from __future__ import annotations

from pathlib import Path

import pandas as pd

from aftax.data.models import TextExample


class CSVDataset:
    def __init__(self, path: str | Path, text_column: str, label_column: str) -> None:
        self.path = Path(path)
        self.text_column = text_column
        self.label_column = label_column

    def load(self) -> list[TextExample]:
        frame = pd.read_csv(self.path)
        examples: list[TextExample] = []
        for idx, row in frame.iterrows():
            examples.append(
                TextExample(
                    example_id=str(idx),
                    text=str(row[self.text_column]),
                    label=str(row[self.label_column]),
                )
            )
        return examples
