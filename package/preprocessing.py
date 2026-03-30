from typing import Optional, Any


class IncrementalLabelEncoder:
    """
    Encodes categorical labels into incremental integers.
    Supports online learning of new labels.
    """

    def __init__(self, unknown_token: Optional[int] = None):
        self.label2idx: dict[Any, int] = {}  # label -> id
        self.idx2label: dict[int, Any] = {}  # id -> label
        self.unknown_token = unknown_token
        if unknown_token is not None: self._add_label(unknown_token)

    def _add_label(self, label):
        """ Registers a new label if it hasn't been seen before. """
        if label not in self.label2idx:
            idx = len(self.label2idx)
            self.label2idx[label] = idx
            self.idx2label[idx] = label

    def _encode(self, label):
        """ Returns the index of a label. """
        if label in self.label2idx:
            return self.label2idx[label]
        elif self.unknown_token is not None:
            return self.label2idx[self.unknown_token]
        else:
            raise ValueError(f"Label '{label}' has not been seen before and unknown_token is not set.")

    def fit(self, labels):
        """ Updates the encoder with a list of labels. """
        for label in labels: self._add_label(label)
        return self

    def transform(self, labels):
        """ Transforms a list of labels into their corresponding indices. """
        output = [self._encode(label) for label in labels]
        return output

    def inverse_transform(self, indices):
        """ Transforms a list of indices back into their original labels. """
        return [self.idx2label[idx] for idx in indices]

    def __len__(self):
        return len(self.label2idx)

    def __call__(self, labels):
        self.fit(labels)
        return self.transform(labels)
