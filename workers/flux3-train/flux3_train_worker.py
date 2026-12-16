"""Offline FLUX.3 Klein base LoRA worker; lifecycle is shared with MOSS."""
import os
from pathlib import Path
import sys

# Keep shared modules named as in the frozen MOSS runtime, without shadow copies.
sys.path.append(str(Path(__file__).resolve().parents[1] / 'moss-train'))

import flux3_contract
import labworker
from moss_train_worker import MossTrainWorker


class Flux3TrainWorker(MossTrainWorker):
    name = 'flux3-train'
    bases = ('flux3',)
    trainer_file = Path(__file__).with_name('flux3_trainer.py')
    kinds = [{'id': 'flux3.train', 'title': 'FLUX.3 Klein · train LoRA', 'output': 'lora',
              'inputs': [], 'params': flux3_contract.PARAMS, 'max_runtime_s': 7 * 86400}]

    def training_contract(self):
        return flux3_contract

    def identify_weights(self, paths):
        flux3_contract.verify_weights(paths)


if __name__ == '__main__':
    labworker.main(Flux3TrainWorker(Path(os.environ.get('TRAINING_ROOT', '/lab/training')),
                                    Path(os.environ.get('MODELS_DIR', '/models'))))
