"""Offline Qwen-Image 2.1 LoRA worker; lifecycle is shared with MOSS."""
import os
from pathlib import Path
import sys

# Keep shared modules named as in the frozen MOSS runtime, without shadow copies.
sys.path.append(str(Path(__file__).resolve().parents[1] / 'moss-train'))

import qwen_contract
import labworker
from moss_train_worker import MossTrainWorker


class QwenTrainWorker(MossTrainWorker):
    name = 'qwen-train'
    bases = ('qwen2',)
    trainer_file = Path(__file__).with_name('qwen_trainer.py')
    kinds = [{'id': 'qwen.train', 'title': 'Qwen-Image 2.1 · train LoRA', 'output': 'lora',
              'inputs': [], 'params': qwen_contract.PARAMS, 'max_runtime_s': 7 * 86400}]

    def training_contract(self):
        return qwen_contract

    def identify_weights(self, paths):
        qwen_contract.verify_weights(paths)


if __name__ == '__main__':
    labworker.main(QwenTrainWorker(Path(os.environ.get('TRAINING_ROOT', '/lab/training')),
                                   Path(os.environ.get('MODELS_DIR', '/models'))))
