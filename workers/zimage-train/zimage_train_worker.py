"""Offline Z-Image Turbo LoRA worker; lifecycle is shared with MOSS."""
import os
from pathlib import Path
import sys

# Keep shared modules named as in the frozen MOSS runtime, without shadow copies.
sys.path.append(str(Path(__file__).resolve().parents[1] / 'moss-train'))

import zimage_contract
import labworker
from moss_train_worker import MossTrainWorker


class ZImageTrainWorker(MossTrainWorker):
    name = 'zimage-train'
    bases = ('zimage',)
    trainer_file = Path(__file__).with_name('zimage_trainer.py')
    kinds = [{'id': 'zimage.train', 'title': 'Z-Image Turbo · train LoRA', 'output': 'lora',
              'inputs': [], 'params': zimage_contract.PARAMS, 'max_runtime_s': 7 * 86400}]

    def training_contract(self):
        return zimage_contract

    def identify_weights(self, paths):
        zimage_contract.verify_weights(paths)


if __name__ == '__main__':
    labworker.main(ZImageTrainWorker(Path(os.environ.get('TRAINING_ROOT', '/lab/training')),
                                     Path(os.environ.get('MODELS_DIR', '/models'))))
