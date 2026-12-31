"""Persist first-observation crops and their sorting results across runs."""

from pathlib import Path
from uuid import uuid4

from capstone_curobo.diagnostics import atomic_json


class ObjectMemory:
    def __init__(self, directory, run_directory, *, move):
        self.directory = Path(directory)
        self.run_directory = run_directory
        self.run_mode = 'execute' if move else 'preview'
        self.records = {}

    def remember(self, target, entry, *, captured_at):
        if 'memory_id' in entry:
            return

        self.directory.mkdir(parents=True, exist_ok=True)
        object_id = uuid4().hex
        image = self.directory / f'{object_id}.jpg'
        temporary_image = image.with_suffix('.jpg.tmp')
        try:
            temporary_image.write_bytes(Path(target['crop']).read_bytes())
            temporary_image.replace(image)
        finally:
            temporary_image.unlink(missing_ok=True)

        record = dict(object_id=object_id, image=image.name, captured_at=captured_at,
                      run_directory=str(self.run_directory), run_mode=self.run_mode,
                      first_target_id=target['target_id'], inventory_id=entry['id'],
                      snapshot=target['snapshot'], decision=None, status='observed',
                      collected_bin=None)
        atomic_json(self.directory / f'{object_id}.json', record)
        self.records[object_id] = record
        entry['memory_id'] = object_id

    def update(self, inventory):
        for entry in inventory:
            object_id = entry.get('memory_id')
            if object_id is None:
                continue
            record = self.records[object_id]
            decision = entry.get('decision')
            status = entry['status'] if decision is not None else 'observed'
            updated = dict(record, decision=decision, status=status,
                           collected_bin=decision['drop_bin'] if status == 'completed' else None)
            if updated != record:
                atomic_json(self.directory / f'{object_id}.json', updated)
                self.records[object_id] = updated

    def invalidate_identity(self, entry):
        object_id = entry['memory_id']
        record = dict(self.records[object_id], status='identity_unconfirmed', collected_bin=None)
        atomic_json(self.directory / f'{object_id}.json', record)
        del self.records[object_id]
        del entry['memory_id']
        entry.pop('decision', None)
