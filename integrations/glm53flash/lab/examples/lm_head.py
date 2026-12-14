# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP1 BF16 alternative. Reject if a single probe logit differs."""

import torch


def project(weight, hidden):
    return torch.mm(hidden, weight.t())
