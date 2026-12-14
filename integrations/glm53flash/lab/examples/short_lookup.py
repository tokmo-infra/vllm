# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Skip external lookups on very short prompts without local hits."""


def bypass(total, local):
    return total < 1024 and local == 0
