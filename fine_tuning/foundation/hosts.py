"""FD host provision: the single trust decision for loading pretrained hosts, tokenizers and datasets.

Pillars pass ``trust_remote_code=TRUST_REMOTE_CODE``; no Pillar decides host-code trust itself.
Code shipped inside a checkpoint, tokenizer or dataset repository is never executed.
"""

TRUST_REMOTE_CODE = False
