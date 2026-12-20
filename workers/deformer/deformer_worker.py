"""Offline DeFormer-M stem separation."""
from pathlib import Path

import labworker
from labworker.stems import RATE, StemWorker, segment_progress, stem_kind


class DeFormer(StemWorker):
    name = 'deformer'
    title = 'DeFormer-M'
    weights = 'deformer_m.pt'
    stems = {
        'drums': 'Drums', 'bass': 'Bass', 'vocals': 'Vocals', 'piano': 'Piano',
        'ac_guitar': 'Acoustic guitar', 'e_guitar': 'Electric guitar', 'wind': 'Wind',
        'pitched_perc': 'Pitched percussion', 'keys': 'Keys', 'sitar': 'Sitar',
        'sfx': 'Sound effects', 'strings': 'Strings',
    }
    kinds = [stem_kind(name, title, stems, 'Return this stem and the remaining mix, or all 12 stems. Noncommercial use only.')]
    kind = kinds[0]['id']

    def load_model(self, path):
        from deformer import Separator, load_model
        return Separator(load_model(path, device='cuda'))

    def separate(self, separator, mix, job, progress):
        total = len(separator._window_starts(mix.shape[-1]))
        with segment_progress(separator.model, job, progress, total):
            return separator.separate(mix, RATE)


if __name__ == '__main__':
    labworker.main(DeFormer(Path('/models')))
