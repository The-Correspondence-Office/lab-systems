"""Offline native Krea2 RAW LoRA worker; lifecycle is shared with MOSS."""
import os
from pathlib import Path
import sys

# Keep shared modules named as in the frozen MOSS runtime, without shadow copies.
sys.path.append(str(Path(__file__).resolve().parents[1] / 'moss-train'))

import krea_contract
import labworker
from moss_train_worker import MossTrainWorker


class KreaTrainWorker(MossTrainWorker):
    name = 'krea-train'
    bases = ('krea2',)
    trainer_file = Path(__file__).with_name('krea_trainer.py')
    kinds = [{'id': 'krea.train', 'title': 'Krea2 RAW · train LoRA', 'output': 'lora',
              'inputs': [], 'params': krea_contract.PARAMS, 'max_runtime_s': 7 * 86400}]

    def training_contract(self):
        return krea_contract

    def identify_weights(self, paths):
        krea_contract.verify_weights(paths)


if __name__ == '__main__':
    labworker.main(KreaTrainWorker(Path(os.environ.get('TRAINING_ROOT', '/lab/training')),
                                   Path(os.environ.get('MODELS_DIR', '/models'))))
