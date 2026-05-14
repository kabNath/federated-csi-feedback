"""federated-csi-feedback: CSI compression with FedAvg, non-IID benchmark."""

from .channel import (
    generate_csi_sample,
    to_angular_delay_domain,
    from_angular_delay_domain,
    truncate_delay,
    zero_pad_delay,
)
from .dataset import (
    CSIDataset,
    CSIDatasetConfig,
    make_client_datasets,
    make_test_dataset,
    CHANNEL_SCENARIOS,
)
from .csinet import CsiNet, CsiNetEncoder, CsiNetDecoder, nmse_db, cosine_similarity
from .federated import (
    federated_train,
    centralised_train,
    local_only_train,
    federated_average,
)

__version__ = "0.1.0"
__all__ = [
    "generate_csi_sample", "to_angular_delay_domain", "from_angular_delay_domain",
    "truncate_delay", "zero_pad_delay",
    "CSIDataset", "CSIDatasetConfig", "make_client_datasets",
    "make_test_dataset", "CHANNEL_SCENARIOS",
    "CsiNet", "CsiNetEncoder", "CsiNetDecoder", "nmse_db", "cosine_similarity",
    "federated_train", "centralised_train", "local_only_train", "federated_average",
]
