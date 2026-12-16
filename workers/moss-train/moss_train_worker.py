"""Headless, offline MOSS LoRA worker. Manifest/validation need neither torch nor CUDA."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import labworker
import checkpoints as ck
import previews
from contract import (PARAMS, REVISION, assets, fingerprint, load_snapshot, normalized_config,
                      local_path, read_json, sha256, stage_snapshot, toolkit_config, validate_params)
from supervisor import supervise


def without_steps(config: dict) -> dict:
    return {key: value for key, value in config.items() if key != 'steps'}


def resume_source(source: Path, identity: dict) -> tuple[str, dict]:
    """The fingerprint and config of a run to resume. It must match identity except for a
    lower or equal step count: a run can continue to more steps, nothing else changes."""
    old = read_json(local_path(source, 'run.json'))
    config = old.get('config')
    if not isinstance(config, dict) or type(config.get('steps')) is not int or config['steps'] > identity['config']['steps']:
        raise ValueError('resume source has more steps or no valid config')
    for key, value in identity.items():
        same = without_steps(old.get(key) or {}) == without_steps(value) if key == 'config' else old.get(key) == value
        if not same:
            # A changed toolkit revision or model file makes old optimizer state unusable.
            raise ValueError(f'resume source is not compatible with this run: {key} differs')
    if old.get('fingerprint') != fingerprint({key: old[key] for key in identity}):
        raise ValueError('resume source fingerprint does not match its identity')
    return old['fingerprint'], config


class MossTrainWorker:
    name = 'moss-train'
    bases = ('sft', 'base')
    trainer_file = Path(__file__).with_name('trainer.py')
    kinds = [{'id': 'moss.train', 'title': 'MOSS Image · train LoRA', 'output': 'lora',
              'inputs': [], 'params': PARAMS, 'max_runtime_s': 7 * 86400}]

    def __init__(self, training_root: Path = Path('/lab/training'), models_dir: Path = Path('/models')):
        self.root = Path(training_root)
        self.models = Path(models_dir)
        self.supervise = supervise

    def training_contract(self):
        # Module lookup keeps the existing MOSS API/identity (and test patches) intact.
        return sys.modules[__name__]

    def identify_weights(self, paths):
        paths['weights'] = {key: {'file': paths[key], 'sha256': sha256(Path(paths[key]))}
                            for key in ('transformer', 'text_encoder', 'vae')}

    def available(self):
        reasons = []
        for base in self.bases:
            try:
                self.training_contract().assets(self.models, base)
                return {self.kinds[0]['id']: None}
            except (OSError, ValueError) as exc:
                reasons.append(f'{base}: {exc}')
        return {self.kinds[0]['id']: '; '.join(reasons)}

    def validate(self, job):
        contract = self.training_contract()
        if type(job.id) is not int or job.id <= 0 or job.kind != self.kinds[0]['id'] or job.inputs:
            raise ValueError(f'{self.kinds[0]["id"]} requires a job ID and no ordinary inputs')
        params = contract.validate_params(job.params)
        if params['resume_from'] == job.id:
            raise ValueError('cannot resume a run into itself')
        snapshot = contract.load_snapshot(self.root, params['dataset'])
        if without_steps(snapshot['config']) != without_steps(normalized_config(params)):
            raise ValueError('training config is not compatible with immutable snapshot')
        contract.assets(self.models, params['base'])

    def prepare(self, job) -> dict:
        contract = self.training_contract()
        self.validate(job)
        params = contract.validate_params(job.params)
        config = normalized_config(params)
        snapshot = contract.load_snapshot(self.root, params['dataset'])
        paths = contract.assets(self.models, params['base'])
        # Full weight content identity prevents cross-model resume even if a local file is
        # replaced under the same name and byte size. No filename/discovery substitution.
        self.identify_weights(paths)
        identity = {'config': config, 'dataset': snapshot['id'], 'snapshot_sha256': snapshot['sha256'],
                    'assets': paths, 'toolkit_revision': REVISION, 'adapter_version': 1,
                    'network': 'lora', 'optimizer': 'adamw', 'lr_scheduler': 'constant'}
        if any('mask' in item for item in snapshot['files']):
            identity['subject_masks'] = {Path(item['image']).name: item.get('mask_sha256') for item in snapshot['files']}
        state = {**identity, 'fingerprint': fingerprint(identity), 'resume_from': params['resume_from']}
        run = local_path(self.root, f'runs/{job.id}')
        run.mkdir(parents=True, exist_ok=True)
        state_path = local_path(run, 'run.json')
        if state_path.exists():
            old = read_json(state_path)
            if fingerprint(old) != fingerprint(state):
                raise ValueError('persistent run is not compatible with this config/dataset/model')
        else:
            ck.atomic_json(state_path, state)
        checkpoint = ck.latest(run, state['fingerprint'])
        if params['resume_from']:
            source = local_path(self.root, f'runs/{params["resume_from"]}')
            source_fp, source_config = resume_source(source, identity)
            if checkpoint is None:
                checkpoint = ck.copy_resume(source, run, source_fp, state['fingerprint'])
        if checkpoint and checkpoint['step'] > params['steps']:
            raise ValueError('checkpoint exceeds configured training steps')
        if config.get('preview_prompts'):
            previews.inventory(run, config, clean=True)
            if params['resume_from']:
                # Retry copying even when the matched checkpoint copy already succeeded.
                previews.copy_resume(source, run, source_fp, source_config, state['fingerprint'], config,
                                     checkpoint['step'])
        stage_snapshot(snapshot, local_path(run, 'dataset'))
        ck.atomic_json(local_path(run, 'trainer.json'), contract.toolkit_config(
            params, run, paths, checkpoint['step'] if checkpoint else 0))
        return state

    def run(self, job, progress):
        contract = self.training_contract()
        if job.cancelled.is_set():
            raise labworker.Cancelled()
        try:
            progress(0, contract.validate_params(job.params)['steps'], 'preparing training')
            state = self.prepare(job)
            run = local_path(self.root, f'runs/{job.id}')
            total = state['config']['steps']
            checkpoint = ck.latest(run, state['fingerprint'])
            completed, cancelled, error = False, False, None
            last_step = checkpoint['step'] if checkpoint else 0
            def event(value):
                nonlocal completed, cancelled, error, last_step
                kind = value['type']
                if kind == 'progress':
                    step = value.get('step')
                    if type(step) is not int or not last_step <= step <= total or value.get('total') != total:
                        raise labworker.JobError('invalid trainer progress')
                    last_step = step
                    progress(step, total, 'training')
                elif kind == 'stage':
                    stage = value.get('stage')
                    if stage not in ('loading models', 'caching dataset', 'training', 'generating previews'):
                        raise labworker.JobError('invalid trainer stage')
                    progress(last_step, total, stage)
                elif kind == 'checkpoint':
                    saved = ck.latest(run, state['fingerprint'])
                    step = value.get('step')
                    if type(step) is not int or not 1 <= step <= total or not saved or saved['step'] < step:
                        raise labworker.JobError('unverified trainer checkpoint')
                elif kind == 'complete':
                    if value.get('step') != total:
                        raise labworker.JobError('incomplete trainer result')
                    completed = True
                elif kind == 'cancelled':
                    cancelled = True
                elif kind == 'error':
                    error = str(value.get('message', 'trainer failed'))[:2000]
                else:
                    raise labworker.JobError('unknown trainer event')
            if job.cancelled.is_set():
                raise labworker.Cancelled()
            # A cancellation after the last save may leave an already-complete checkpoint.
            if checkpoint and checkpoint['step'] == total and previews.ready(run, state['fingerprint'], state['config']):
                completed, code = True, 0
            else:
                command = [sys.executable, str(self.trainer_file.resolve()),
                           str(run / 'trainer.json'), str(run)]
                code = self.supervise(command, run, job, event, run / 'train.log')
            if job.cancelled.is_set() or cancelled:
                raise labworker.Cancelled()
            if code != 0 or error or not completed:
                raise labworker.JobError(error or f'trainer exited {code} without a final result; see persistent train.log')
            checkpoint = ck.latest(run, state['fingerprint'])
            if not checkpoint or checkpoint['step'] != total:
                raise labworker.JobError('trainer did not save the final checkpoint')
            if not previews.ready(run, state['fingerprint'], state['config']):
                raise labworker.JobError('trainer did not publish required previews')
            job.out_dir.mkdir(parents=True, exist_ok=True)
            if any(job.out_dir.iterdir()):
                raise labworker.JobError('training output directory is not empty')
            shutil.copyfile(checkpoint['path'] / 'adapter.safetensors', job.out_dir / 'final.safetensors')
            return ['final.safetensors'], {'config': state['config'], 'dataset': state['dataset'],
                'dataset_sha256': state['snapshot_sha256'], 'base': state['config']['base'],
                'name': state['config']['name'], 'trigger': state['config']['trigger'],
                'toolkit_revision': REVISION, 'fingerprint': state['fingerprint'], 'steps': total,
                'assets': state['assets'], 'resume_from': state['resume_from']}
        except (ValueError, OSError) as exc:
            raise labworker.JobError(str(exc)) from None


if __name__ == '__main__':
    labworker.main(MossTrainWorker(Path(os.environ.get('TRAINING_ROOT', '/lab/training')),
                                  Path(os.environ.get('MODELS_DIR', '/models'))))
